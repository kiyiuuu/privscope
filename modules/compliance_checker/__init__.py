"""Module 4: Privacy Compliance Comparison.

Compares declared privacy policy fields with actual network request fields
using LLM-based semantic alignment and set operations.
"""

from .semantic_align import SemanticAligner
from .set_compare import SetComparator

__all__ = ["SemanticAligner", "SetComparator"]
