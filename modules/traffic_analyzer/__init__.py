"""Module 3: Network Traffic Analysis with mitmproxy.

Captures HTTP/HTTPS traffic during UI automation, extracts request fields,
and builds "Page-Control-Field" triple mapping for privacy behavior tracking.
"""

from .mitm_proxy import MitmProxyCapture
from .field_extractor import FieldExtractor

__all__ = ["MitmProxyCapture", "FieldExtractor"]
