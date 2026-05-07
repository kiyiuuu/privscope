"""mitmproxy-based traffic capture for mini-program network monitoring.

Sets up a man-in-the-middle proxy to intercept HTTP/HTTPS requests from the
mini-program during UI automation. Associates each request with the UI action
that triggered it via timestamp correlation and builds the evidence chain.
"""

import json
import os
import time
import threading
from pathlib import Path
from typing import List, Dict, Optional, Callable
from mitmproxy import ctx, http
from mitmproxy.tools import main
from config.settings import settings
from utils import logger


class RequestCaptureAddon:
    """mitmproxy addon that captures and logs HTTP/HTTPS requests."""

    def __init__(self):
        self.requests: List[Dict] = []
        self.lock = threading.Lock()

    def request(self, flow: http.HTTPFlow):
        """Capture request details."""
        req = flow.request
        record = {
            "timestamp": time.time(),
            "url": req.pretty_url,
            "method": req.method,
            "host": req.host,
            "path": req.path,
            "headers": dict(req.headers),
            "query_params": dict(req.query or {}),
            "content_type": req.headers.get("Content-Type", ""),
        }

        # Parse request body for form data or JSON
        if req.method in ("POST", "PUT", "PATCH"):
            try:
                if "application/json" in record["content_type"]:
                    record["body"] = req.json()
                elif "application/x-www-form-urlencoded" in record["content_type"]:
                    record["body"] = dict(req.urlencoded_form or {})
                else:
                    record["body"] = req.text[:2000] if req.text else ""
            except Exception:
                record["body"] = req.text[:1000] if req.text else ""

        with self.lock:
            self.requests.append(record)

    def response(self, flow: http.HTTPFlow):
        """Attach response info to the matching request."""
        with self.lock:
            for record in reversed(self.requests):
                if record["url"] == flow.request.pretty_url and "response" not in record:
                    record["response_status"] = flow.response.status_code
                    try:
                        body = flow.response.text
                        record["response_body"] = body[:2000] if body else ""
                    except Exception:
                        record["response_body"] = ""
                    break

    def get_and_clear(self) -> List[Dict]:
        """Atomically get and clear captured requests."""
        with self.lock:
            data = list(self.requests)
            self.requests = []
        return data


class MitmProxyCapture:
    """
    Manages mitmproxy lifecycle for capturing mini-program network traffic.

    Usage:
        proxy = MitmProxyCapture()
        proxy.start()
        # ... run UI automation ...
        requests = proxy.stop_and_collect()
        proxy.build_triple_map(requests, interaction_log)
    """

    def __init__(self, port: int = None, listen_host: str = None):
        self.port = port or settings.mitm_port
        self.listen_host = listen_host or settings.mitm_listen_host
        self.addon = RequestCaptureAddon()
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self):
        """Start mitmproxy in a background thread."""
        logger.info(f"Starting mitmproxy on {self.listen_host}:{self.port}")
        self._running = True
        self._thread = threading.Thread(target=self._run_proxy, daemon=True)
        self._thread.start()
        time.sleep(1.5)
        logger.info("mitmproxy started")

    def _run_proxy(self):
        """Internal: run the mitmproxy event loop."""
        try:
            opts = main.options.Options(
                listen_host=self.listen_host,
                listen_port=self.port,
            )
            master = main.master.Master(opts)
            master.addons.add(self.addon)
            master.run()
        except Exception as e:
            logger.error(f"mitmproxy error: {e}")
            self._running = False

    def stop_and_collect(self) -> List[Dict]:
        """Stop proxy and return captured requests."""
        self._running = False
        requests = self.addon.get_and_clear()
        logger.info(f"Collected {len(requests)} requests from mitmproxy")
        return requests

    def get_pending(self) -> List[Dict]:
        """Get currently captured requests without stopping."""
        return self.addon.get_and_clear()

    @staticmethod
    def build_triple_map(requests: List[Dict], interaction_log: List[Dict],
                          time_window: float = 3.0) -> List[Dict]:
        """
        Build "Page-Control-Field" triple mapping.

        Associates each captured request with the UI action that triggered it
        using timestamp correlation within a sliding time window.

        Args:
            requests: captured HTTP requests from mitmproxy
            interaction_log: UI interaction records from explorer
            time_window: max time (seconds) between action and request for correlation

        Returns:
            List of triple records: {page, control, field, request_url, ...}
        """
        triples = []
        interactions_by_time = sorted(interaction_log, key=lambda r: r["timestamp"])
        requests_by_time = sorted(requests, key=lambda r: r["timestamp"])

        req_idx = 0
        for interaction in interactions_by_time:
            action_time = interaction["timestamp"]

            # Find requests within window after this action
            window_start = action_time
            window_end = action_time + time_window

            while req_idx < len(requests_by_time) and requests_by_time[req_idx]["timestamp"] < window_start:
                req_idx += 1

            matched_reqs = []
            while req_idx < len(requests_by_time) and requests_by_time[req_idx]["timestamp"] <= window_end:
                matched_reqs.append(requests_by_time[req_idx])
                req_idx += 1

            if not matched_reqs:
                # Action with no network request — still record
                triples.append({
                    "page": f"page_{interaction['source_page_hash'] % 10000}",
                    "control_grid": interaction["grid_cell"],
                    "control_texts": [
                        d.get("ocr_text", "") for d in interaction.get("detections", [])
                    ],
                    "fields": [],
                    "request_urls": [],
                })
            else:
                for req in matched_reqs:
                    fields = FieldExtractor.extract_sensitive_fields(req)
                    triples.append({
                        "page": f"page_{interaction['source_page_hash'] % 10000}",
                        "control_grid": interaction["grid_cell"],
                        "control_texts": [
                            d.get("ocr_text", "") for d in interaction.get("detections", [])
                        ],
                        "fields": list(fields.keys()),
                        "field_details": fields,
                        "request_url": req["url"],
                        "request_method": req["method"],
                        "response_status": req.get("response_status", 0),
                        "timestamp": req["timestamp"],
                    })

        logger.info(f"Built {len(triples)} page-control-field triples")
        return triples

    @staticmethod
    def save_actual_calls(triples: List[Dict], app_name: str) -> str:
        """Save the "actual_calls.json" file for compliance checking."""
        # Aggregate all unique field names from captured requests
        all_fields = set()
        field_details = {}
        for t in triples:
            for fname, fval in t.get("field_details", {}).items():
                all_fields.add(fname)
                if fname not in field_details:
                    field_details[fname] = []
                field_details[fname].append({
                    "value_sample": str(fval)[:100],
                    "request_url": t.get("request_url", ""),
                    "control_texts": t.get("control_texts", []),
                })

        output = {
            "app_name": app_name,
            "total_requests": len(triples),
            "unique_fields": sorted(list(all_fields)),
            "field_details": {k: v[:5] for k, v in field_details.items()},
            "triples": triples,
        }

        path = os.path.join(settings.outputs_dir, f"{app_name}_actual_calls.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        logger.info(f"Actual calls saved to {path}")
        return path
