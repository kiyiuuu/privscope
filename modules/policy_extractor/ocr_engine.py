"""OCR engine for image-based privacy policy extraction using PaddleOCR."""

from pathlib import Path
from typing import Union, List
import numpy as np
from PIL import Image
from utils import logger, timeit


class OCRPolicyEngine:
    """Extract text from image-based privacy policies using PaddleOCR."""

    _instance = None

    def __init__(self, lang: str = "ch", use_gpu: bool = True):
        self.lang = lang
        self.use_gpu = use_gpu
        self._ocr = None

    @property
    def ocr(self):
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
                self._ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang=self.lang,
                    use_gpu=self.use_gpu,
                    show_log=False,
                )
                logger.info("PaddleOCR initialized successfully")
            except ImportError:
                logger.error("PaddleOCR not installed. Install with: pip install paddleocr paddlepaddle")
                raise
        return self._ocr

    @classmethod
    def get_instance(cls, lang: str = "ch", use_gpu: bool = True):
        if cls._instance is None:
            cls._instance = cls(lang=lang, use_gpu=use_gpu)
        return cls._instance

    @timeit
    def extract(self, source: Union[str, Path, np.ndarray, Image.Image]) -> str:
        """
        Extract text from a privacy policy image.

        Args:
            source: image file path, numpy array, or PIL Image

        Returns:
            Extracted text string
        """
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"Image not found: {path}")
            image = str(path)
        elif isinstance(source, np.ndarray):
            image = source
        elif isinstance(source, Image.Image):
            image = np.array(source)
        else:
            raise ValueError(f"Unsupported image source type: {type(source)}")

        results = self.ocr.ocr(image, cls=True)
        if not results or not results[0]:
            logger.warning("OCR returned no text")
            return ""

        # Extract text lines and preserve order (top-to-bottom, left-to-right)
        lines = []
        for group in results[0]:
            if group and len(group) >= 2:
                text = group[1][0] if isinstance(group[1], (list, tuple)) else str(group[1])
                bbox = group[0]
                y_center = sum(p[1] for p in bbox) / len(bbox)
                lines.append((y_center, text))

        # Sort by vertical position
        lines.sort(key=lambda x: x[0])
        text = "\n".join(line for _, line in lines)

        text = self._postprocess(text)
        logger.info(f"OCR extracted {len(text)} characters")
        return text

    def _postprocess(self, text: str) -> str:
        """Clean OCR results: fix common issues, add punctuation, normalize."""
        import re

        # Remove excessive whitespace
        text = re.sub(r"\s{2,}", " ", text)

        # Fix common OCR errors for Chinese text
        replacements = {
            "巳": "已", "曰": "日", "胨": "张", "汨": "泊",
            "＋": "+", "＿": "_", "亻": "任", "认": "认",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)

        # Remove UI button text remnants
        ui_noise = ["确认", "取消", "关闭", "我知道了", "已阅读并同意", "同意并继续", "不同意"]
        for noise in ui_noise:
            text = text.replace(noise, "")

        return text.strip()
