"""Request field extraction and sensitive field identification.

Extracts parameter fields from captured HTTP requests and identifies
those that may carry personal/privacy-sensitive data.
"""

import re
from typing import Dict, List, Any
from utils import logger


class FieldExtractor:
    """Extract and classify fields from captured HTTP requests."""

    SENSITIVE_PATTERNS = {
        # Personal identifiers
        "phone": r"(phone|mobile|tel|cell|手机|电话|mobilephone)",
        "id_card": r"(idcard|id_card|identity|身份证|证件号|cert)",
        "name": r"(name|username|realname|real_name|姓名|用户名|昵称|nickname)",
        "email": r"(email|mail|邮箱|e_mail)",
        # Location
        "location": r"(location|loc|lat|lng|longitude|latitude|gps|位置|坐标|经纬度|地址|address|addr)",
        # Device info
        "device": r"(device|imei|imsi|mac|android_id|oaid|设备|deviceid|device_id|uuid|udid)",
        "network": r"(ip|wifi|ssid|bssid|network|网络)",
        # Account / auth
        "account": r"(account|token|password|pwd|pass|auth|session|账号|密码|登录|token)",
        "openid": r"(openid|open_id|unionid|union_id)",
        # Financial
        "bank": r"(bank|card|银行卡|account|支付|payment|pay)",
        # Biometric / media
        "media": r"(photo|image|picture|camera|video|audio|voice|照片|图片|视频|音频|voice)",
        "health": r"(health|medical|step|heart|sleep|健康|医疗|病历)",
        # Contacts
        "contact": r"(contact|friend|address_book|通讯录|联系人)",
        # Other sensitive
        "birth": r"(birth|birthday|age|gender|生日|年龄|性别)",
        "app_list": r"(app_list|package|installed|应用列表)",
    }

    @classmethod
    def extract_sensitive_fields(cls, request: Dict) -> Dict[str, Any]:
        """
        Extract fields from a request that may contain sensitive data.

        Args:
            request: captured HTTP request dict from mitmproxy

        Returns:
            Dict of {field_name: field_value} for sensitive fields only
        """
        sensitive = {}

        # Extract from query params
        for key, value in (request.get("query_params", {}) or {}).items():
            if cls._is_sensitive(key):
                sensitive[f"query.{key}"] = value

        # Extract from body
        body = request.get("body", {})
        if isinstance(body, dict):
            cls._extract_from_dict(body, "", sensitive)
        elif isinstance(body, list):
            for item in body:
                if isinstance(item, dict):
                    cls._extract_from_dict(item, "", sensitive)
        elif isinstance(body, str):
            # Try to parse JSON string body
            try:
                import json
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    cls._extract_from_dict(parsed, "", sensitive)
            except (json.JSONDecodeError, ValueError):
                pass

        # Extract from URL path (often contains IDs)
        for pattern_name, pattern in cls.SENSITIVE_PATTERNS.items():
            if re.search(pattern, request.get("path", ""), re.IGNORECASE):
                if f"url.{pattern_name}" not in sensitive:
                    sensitive[f"url.{pattern_name}"] = request["path"]

        return sensitive

    @classmethod
    def _extract_from_dict(cls, data: Dict, prefix: str, result: Dict):
        """Recursively extract sensitive fields from nested dicts."""
        for key, value in data.items():
            full_key = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                cls._extract_from_dict(value, full_key, result)
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, dict):
                        cls._extract_from_dict(item, f"{full_key}[{i}]", result)
            elif cls._is_sensitive(key):
                result[full_key] = value

    @classmethod
    def _is_sensitive(cls, field_name: str) -> bool:
        """Check if a field name matches known sensitive patterns."""
        field_lower = field_name.lower()
        for pattern in cls.SENSITIVE_PATTERNS.values():
            if re.search(pattern, field_lower):
                return True
        return False

    @classmethod
    def extract_all_fields(cls, request: Dict) -> Dict[str, Any]:
        """Extract all fields from a request (not just sensitive ones)."""
        all_fields = {}

        # Query params
        for key, value in (request.get("query_params", {}) or {}).items():
            all_fields[f"query.{key}"] = value

        # Body
        body = request.get("body", {})
        if isinstance(body, dict):
            cls._extract_all(body, "", all_fields)
        elif isinstance(body, str):
            try:
                import json
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    cls._extract_all(parsed, "", all_fields)
            except (json.JSONDecodeError, ValueError):
                all_fields["_raw_body"] = body[:200]

        return all_fields

    @classmethod
    def _extract_all(cls, data: Dict, prefix: str, result: Dict):
        """Recursively extract all leaf fields from nested dicts."""
        for key, value in data.items():
            full_key = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                cls._extract_all(value, full_key, result)
            elif isinstance(value, list):
                result[full_key] = f"[list of {len(value)} items]"
            else:
                result[full_key] = value
