"""Module 1: Multi-modal Privacy Policy Field Extraction.

Handles three types of privacy policy formats:
  1. Structured JSON files (e.g. privacy.json)
  2. Rich-text HTML pages (WebView content)
  3. Image-based policies (screenshots / popups)

Pipeline: Classify -> Parse/OCR -> Normalize text -> LLM extract fields -> Structured JSON
"""

from .classifier import PolicyClassifier
from .json_parser import JSONPolicyParser
from .html_parser import HTMLPolicyParser
from .ocr_engine import OCRPolicyEngine
from .llm_extractor import LLMFieldExtractor

__all__ = [
    "PolicyClassifier",
    "JSONPolicyParser",
    "HTMLPolicyParser",
    "OCRPolicyEngine",
    "LLMFieldExtractor",
]
