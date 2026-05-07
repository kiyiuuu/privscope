"""Rich-text HTML privacy policy parser. Extracts and cleans WebView content."""

import re
from pathlib import Path
from typing import List
from utils import logger, timeit


class HTMLPolicyParser:
    """Extract and clean privacy policy text from HTML/rich-text pages."""

    # Tags to fully remove (non-semantic)
    REMOVE_TAGS = [
        "script", "style", "noscript", "iframe", "link", "meta",
        "nav", "footer", "header", "aside", "ad", "advertisement",
    ]
    # Common UI patterns to strip
    UI_PATTERNS = [
        r"(返回|关闭|取消|确认|我知道了|已阅读|同意|不同意)\s*[»>]?",
        r"(Copyright|版权|©|All Rights Reserved).*",
        r"(导航|菜单|首页|我的|设置|搜索)\s*[|/]?\s*",
        r"(ICP备|公网安备|备案号).*",
    ]

    @classmethod
    @timeit
    def parse(cls, source) -> str:
        """
        Extract clean text from HTML privacy policy page.

        Args:
            source: file path (str/Path) or HTML string

        Returns:
            Cleaned plain text suitable for LLM input
        """
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.exists() and path.is_file():
                html = path.read_text(encoding="utf-8", errors="ignore")
            else:
                html = str(source)
        else:
            html = str(source)

        text = cls._strip_html(html)
        text = cls._clean_text(text)
        logger.info(f"HTML parser extracted {len(text)} chars of clean text")
        return text

    @classmethod
    def _strip_html(cls, html: str) -> str:
        """Remove HTML tags and extract body text."""
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")

        # Remove non-semantic elements
        for tag in cls.REMOVE_TAGS:
            for elem in soup.find_all(tag):
                elem.decompose()

        # Remove hidden elements
        for elem in soup.find_all(style=re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.I)):
            elem.decompose()

        # Try to find main content area
        main = soup.find("main") or soup.find("article") or soup.find("body")
        if main:
            text = main.get_text(separator="\n", strip=True)
        else:
            text = soup.get_text(separator="\n", strip=True)

        return text

    @classmethod
    def _clean_text(cls, text: str) -> str:
        """Clean extracted text: remove UI noise, normalize whitespace."""
        for pattern in cls.UI_PATTERNS:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE)

        # Remove URLs
        text = re.sub(r"https?://\S+", "", text)

        # Remove consecutive empty lines
        text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)

        # Remove lines that are too short (likely UI fragments)
        lines = text.split("\n")
        lines = [l.strip() for l in lines]
        lines = [l for l in lines if len(l) >= 3]
        text = "\n".join(lines)

        return text.strip()
