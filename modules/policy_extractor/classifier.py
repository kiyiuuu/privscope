"""Policy type classification for routing to the correct parser."""

from enum import Enum
from pathlib import Path
from utils import logger


class PolicyType(Enum):
    JSON = "json"
    HTML = "html"
    IMAGE = "image"
    UNKNOWN = "unknown"


class PolicyClassifier:
    """Determine policy format type based on file extension, content, and structure."""

    JSON_KEYWORDS = ["privacy.json", "policy.json", "/privacy/"]
    HTML_TAGS = ["<html", "<body", "<div", "<p", "<text", "<view", "<wxml"]
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

    @classmethod
    def classify(cls, source) -> PolicyType:
        """
        Classify the privacy policy source.

        Args:
            source: file path (str/Path), raw text content, or PIL Image

        Returns:
            PolicyType enum value
        """
        # Check if it's a file path
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.suffix.lower() in cls.IMAGE_EXTENSIONS:
                logger.info(f"Classified as IMAGE by extension: {path.suffix}")
                return PolicyType.IMAGE

            if path.exists() and path.is_file():
                lower_name = path.name.lower()
                if any(kw in lower_name for kw in cls.JSON_KEYWORDS):
                    logger.info(f"Classified as JSON by filename: {path.name}")
                    return PolicyType.JSON

                content = path.read_text(encoding="utf-8", errors="ignore")[:2000]
            else:
                content = str(source)
        else:
            content = str(source) if source else ""

        # Content-based classification
        content_stripped = content.strip()

        if content_stripped.startswith("{") or content_stripped.startswith("["):
            logger.info("Classified as JSON by content structure")
            return PolicyType.JSON

        tag_lower = content_stripped[:500].lower()
        if any(tag in tag_lower for tag in cls.HTML_TAGS):
            logger.info("Classified as HTML by tag detection")
            return PolicyType.HTML

        # Heuristic: long text with Chinese characters → treat as HTML/rich-text
        chinese_chars = sum(1 for c in tag_lower if '一' <= c <= '鿿')
        if chinese_chars > 20 and len(tag_lower) > 100:
            logger.info("Classified as HTML (rich-text heuristics)")
            return PolicyType.HTML

        logger.warning("Unable to classify policy type, defaulting to HTML")
        return PolicyType.HTML
