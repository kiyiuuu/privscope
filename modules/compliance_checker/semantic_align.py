"""LLM-based semantic field alignment between declared and actual fields.

Handles synonym matching (e.g. "位置信息" ↔ "GPS坐标"), different naming
conventions, and Chinese/English cross-language equivalence.
"""

import json
from typing import List, Dict, Set, Tuple
from openai import OpenAI
from config.settings import settings
from config.prompts import PROMPT_TEMPLATES
from utils import logger, safe_json_parse


class SemanticAligner:
    """
    Use LLM to semantically align declared privacy fields with actual request fields.

    This is the key component that handles the "fuzzy matching" problem where
    privacy policy declarations and actual API parameter names use different
    terminology for the same data type.
    """

    # Pre-built synonym mapping (used as fallback / augmentation)
    SYNONYM_MAP = {
        "位置信息": ["GPS坐标", "经纬度", "location", "lat", "lng", "longitude", "latitude", "定位", "地址"],
        "手机号": ["电话号码", "手机号码", "phone", "mobile", "tel", "phone_number", "mobilephone"],
        "设备标识": ["IMEI", "device_id", "deviceId", "android_id", "oaid", "uuid", "MAC", "设备ID"],
        "身份证号": ["身份证", "证件号", "id_card", "idcard", "identity_number"],
        "姓名": ["用户名", "昵称", "name", "username", "nickname", "real_name"],
        "邮箱": ["电子邮件", "email", "mail", "e_mail"],
        "银行卡号": ["银行卡", "卡号", "bank_card", "card_number", "account"],
        "通讯录": ["联系人", "好友", "contact", "address_book", "friend"],
        "相册": ["照片", "图片", "photo", "image", "picture"],
        "摄像头": ["相机", "camera", "拍照"],
        "麦克风": ["录音", "microphone", "audio", "voice"],
        "设备信息": ["设备型号", "系统版本", "device_model", "os_version", "screen_size"],
        "网络信息": ["IP地址", "WiFi", "network", "ip_address", "wifi", "ssid"],
    }

    def __init__(self):
        self.client = self._init_client()
        self.prompt_template = PROMPT_TEMPLATES["semantic_alignment"]

    def _init_client(self) -> OpenAI:
        try:
            client = OpenAI(base_url=settings.llm_api_base, api_key=settings.llm_api_key)
            client.models.list()
            return client
        except Exception:
            if settings.use_openai_fallback and settings.openai_api_key:
                return OpenAI(api_key=settings.openai_api_key)
            raise RuntimeError("No LLM backend available for semantic alignment")

    def align(self, declared_fields: List[Dict], actual_fields: List[str]) -> Dict:
        """
        Align declared privacy policy fields with actual request fields.

        Args:
            declared_fields: from Module 1 output
            actual_fields: unique field name strings from Module 3 output

        Returns:
            Dict with keys: matches, unmatched_declared, unmatched_actual, aligned_map
        """
        if not declared_fields and not actual_fields:
            return {"matches": [], "unmatched_declared": [], "unmatched_actual": [], "aligned_map": {}}

        # 1. Fast pre-matching with synonym map
        quick_matches, remaining_declared, remaining_actual = self._quick_match(
            declared_fields, actual_fields
        )

        # 2. LLM-based semantic matching for remaining fields
        if remaining_declared and remaining_actual:
            llm_matches = self._llm_align(remaining_declared, remaining_actual)
        else:
            llm_matches = []

        # 3. Merge results
        all_matches = quick_matches + llm_matches
        matched_actual = set()
        matched_declared = set()
        for m in all_matches:
            matched_declared.add(m["declared"])
            matched_actual.add(m["actual"])

        # Find unmatched
        decl_texts = [d.get("data_type", str(d)) for d in declared_fields]
        unmatched_declared = [d for d in decl_texts if d not in matched_declared]
        unmatched_actual = [a for a in actual_fields if a not in matched_actual]

        # Build aligned map: actual_field_name -> declared_field_name
        aligned_map = {m["actual"]: m["declared"] for m in all_matches}

        result = {
            "matches": all_matches,
            "unmatched_declared": unmatched_declared,
            "unmatched_actual": unmatched_actual,
            "aligned_map": aligned_map,
        }
        logger.info(f"Alignment: {len(all_matches)} matched, "
                     f"{len(unmatched_declared)} unmatched declared, "
                     f"{len(unmatched_actual)} unmatched actual")
        return result

    def _quick_match(self, declared_fields: List[Dict],
                     actual_fields: List[str]) -> Tuple[List[Dict], List[str], List[str]]:
        """Fast matching using synonym map and string similarity."""
        matches = []
        matched_actual_idx = set()

        for field_dict in declared_fields:
            dtype = field_dict.get("data_type", "")
            if not dtype:
                continue
            synonyms = self.SYNONYM_MAP.get(dtype, [dtype])
            # Also add the field name itself as a synonym
            all_variants = [dtype] + synonyms

            for idx, actual in enumerate(actual_fields):
                if idx in matched_actual_idx:
                    continue
                actual_lower = actual.lower()
                for variant in all_variants:
                    if variant.lower() in actual_lower or actual_lower in variant.lower():
                        matches.append({
                            "declared": dtype,
                            "actual": actual,
                            "confidence": 0.9,
                            "method": "synonym",
                        })
                        matched_actual_idx.add(idx)
                        break

        remaining_actual = [a for i, a in enumerate(actual_fields) if i not in matched_actual_idx]
        matched_declared = {m["declared"] for m in matches}
        remaining_declared = [
            d.get("data_type", "") for d in declared_fields
            if d.get("data_type", "") not in matched_declared
        ]
        remaining_declared = [d for d in remaining_declared if d]  # Filter empty

        logger.debug(f"Quick match: {len(matches)} matched, "
                      f"{len(remaining_declared)} remaining declared, "
                      f"{len(remaining_actual)} remaining actual")
        return matches, remaining_declared, remaining_actual

    def _llm_align(self, declared_texts: List[str], actual_fields: List[str]) -> List[Dict]:
        """Use LLM for semantic alignment of unmatched fields."""
        try:
            prompt = self.prompt_template.format(
                declared_fields=json.dumps(declared_texts, ensure_ascii=False),
                actual_fields=json.dumps(actual_fields, ensure_ascii=False),
            )
            response = self.client.chat.completions.create(
                model=settings.llm_model_name,
                messages=[
                    {"role": "system", "content": "你是一个精确的字段语义对齐工具。只返回JSON格式结果。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.05,
                max_tokens=settings.llm_max_tokens,
            )
            raw = response.choices[0].message.content.strip()
            result = safe_json_parse(raw)
            matches = result.get("matches", [])
            for m in matches:
                m.setdefault("method", "llm")
            return matches
        except Exception as e:
            logger.warning(f"LLM alignment failed, using fallback: {e}")
            return self._fallback_align(declared_texts, actual_fields)

    def _fallback_align(self, declared: List[str], actual: List[str]) -> List[Dict]:
        """Fallback: fuzzy string matching using character overlap."""
        matches = []
        for d in declared:
            best_actual = None
            best_score = 0.0
            for a in actual:
                common = len(set(d) & set(a))
                score = common / max(len(set(d) | set(a)), 1)
                if score > best_score and score > 0.3:
                    best_score = score
                    best_actual = a
            if best_actual:
                matches.append({
                    "declared": d,
                    "actual": best_actual,
                    "confidence": round(best_score, 2),
                    "method": "fuzzy",
                })
        return matches
