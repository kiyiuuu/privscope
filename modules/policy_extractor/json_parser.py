"""JSON privacy policy parser. Handles structured privacy.json files."""

import json
from pathlib import Path
from typing import List, Dict, Any
from utils import logger, timeit


class JSONPolicyParser:
    """Parse structured JSON privacy policy files directly."""

    FIELD_KEYWORDS = [
        "信息类型", "数据类型", "data_type", "dataType", "type",
        "infoType", "info_type", "收集信息", "收集字段", "字段名",
        "个人信息", "敏感信息", "collection", "collect",
    ]
    PURPOSE_KEYWORDS = [
        "使用目的", "目的", "purpose", "用途", "使用场景",
        "use", "usage", "处理目的",
    ]
    SCENARIO_KEYWORDS = [
        "场景", "scenario", "触发场景", "业务场景",
        "功能", "function", "module",
    ]

    @classmethod
    @timeit
    def parse(cls, source) -> List[Dict[str, str]]:
        """
        Parse a JSON privacy policy file.

        Args:
            source: file path (str/Path) or JSON string

        Returns:
            List of extracted field dicts
        """
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.exists() and path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
            else:
                data = json.loads(str(source))
        else:
            data = source

        fields = []
        if isinstance(data, dict):
            fields = cls._extract_from_dict(data)
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    fields.extend(cls._extract_from_dict(item))

        logger.info(f"JSON parser extracted {len(fields)} fields")
        return fields

    @classmethod
    def _extract_from_dict(cls, data: Dict[str, Any]) -> List[Dict[str, str]]:
        """Recursively search for privacy-related field entries in a dict."""
        fields = []

        # Direct field list: {"privacy_policy": [...]} or {"collections": [...]}
        for key in ["privacy_policy", "privacyPolicy", "collections",
                     "data_collection", "dataCollection", "fields",
                     "personal_info", "personalInfo"]:
            if key in data and isinstance(data[key], list):
                for entry in data[key]:
                    if isinstance(entry, dict):
                        parsed = cls._parse_field_entry(entry)
                        if parsed:
                            fields.append(parsed)

        # Nested search
        if not fields:
            for key, value in data.items():
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict):
                            parsed = cls._parse_field_entry(item)
                            if parsed:
                                fields.append(parsed)

        return fields

    @classmethod
    def _parse_field_entry(cls, entry: Dict[str, Any]) -> Dict[str, str]:
        """Parse a single field entry, matching known key patterns."""
        result = {
            "data_type": "未说明",
            "purpose": "未说明",
            "scenario": "未说明",
            "shared_with": "未说明",
            "storage_duration": "未说明",
        }

        for key, value in entry.items():
            key_lower = key.lower()
            val = str(value) if value else "未说明"

            if any(kw in key_lower for kw in cls.FIELD_KEYWORDS):
                result["data_type"] = val
            elif any(kw in key_lower for kw in cls.PURPOSE_KEYWORDS):
                result["purpose"] = val
            elif any(kw in key_lower for kw in cls.SCENARIO_KEYWORDS):
                result["scenario"] = val
            elif key_lower in ["shared_with", "sharedwith", "third_party", "第三方", "共享"]:
                result["shared_with"] = val
            elif key_lower in ["storage", "retention", "存储", "保留", "保存期限"]:
                result["storage_duration"] = val

        if result["data_type"] == "未说明":
            return None
        return result
