"""OCR-based UI control text labeler.

Extracts text labels near detected UI controls to identify privacy-sensitive inputs.
"""

import numpy as np
from PIL import Image
from typing import List, Dict, Optional, Tuple
from modules.policy_extractor.ocr_engine import OCRPolicyEngine
from utils import logger


class OCRLabeler:
    """Label UI controls with text from nearby screen regions using OCR."""

    SENSITIVE_KEYWORDS = [
        "手机号", "手机号码", "电话号码", "电话",
        "身份证", "身份证号", "证件号", "证件号码",
        "位置", "定位", "GPS", "经纬度", "地址", "详细地址",
        "姓名", "真实姓名", "用户名", "昵称",
        "邮箱", "电子邮件", "E-mail",
        "银行卡", "卡号", "银行账号",
        "设备", "IMEI", "设备标识", "MAC", "设备信息",
        "通讯录", "联系人", "好友",
        "相册", "相机", "摄像头", "麦克风", "存储",
        "健康", "医疗", "病历",
        "密码", "支付密码", "交易密码",
        "授权", "权限", "同意", "允许",
    ]

    def __init__(self):
        self.ocr = OCRPolicyEngine.get_instance()

    def label_control(self, image: Image.Image, bbox: Tuple[int, int, int, int],
                      expand_ratio: float = 1.5) -> str:
        """Extract text label associated with a single UI control."""
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        # Expand region to capture labels
        ex = int(w * (expand_ratio - 1) / 2)
        ey = int(h * (expand_ratio - 1) / 2)
        nx1 = max(0, x1 - ex)
        ny1 = max(0, y1 - ey)
        nx2 = min(image.width, x2 + ex)
        ny2 = min(image.height, y2 + ey)

        crop = image.crop((nx1, ny1, nx2, ny2))
        text = self.ocr.extract(np.array(crop))
        return text.strip() if text else ""

    def label_all(self, image, detections: List[Dict]) -> List[Dict]:
        """Label all detected UI controls with OCR text and sensitivity flags."""
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")

        for det in detections:
            bbox = det["bbox"]
            text = self.label_control(image, bbox)
            det["ocr_text"] = text
            det["is_sensitive"] = self._check_sensitive(text)
            det["sensitive_keywords"] = self._find_keywords(text)

        return detections

    def _check_sensitive(self, text: str) -> bool:
        if not text:
            return False
        text_lower = text.lower()
        return any(kw in text_lower or kw in text for kw in self.SENSITIVE_KEYWORDS)

    def _find_keywords(self, text: str) -> List[str]:
        if not text:
            return []
        found = []
        for kw in self.SENSITIVE_KEYWORDS:
            if kw in text or kw.lower() in text.lower():
                found.append(kw)
        return found
