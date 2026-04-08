"""
stegavault.api.server
----------------------
Lightweight local HTTP API server that the Web UI calls via fetch().

Runs on http://localhost:7777 by default.
All file processing happens locally — nothing is transmitted externally.

Endpoints
---------
GET  /health         → {"status": "ok", "version": "0.1.0"}
POST /embed          → multipart: carrier, payload, method, password, level
                       → {"psnr_db", "ssim", "payload_bits", "method", "stego_b64"}
POST /extract        → multipart: stego, method, password, level
                       → {"size_bytes", "payload_b64", "text_preview"}
POST /analyse        → multipart: image
                       → {"verdict", "confidence", "detectors", "metrics"}
GET  /capacity       → ?carrier_b64=…&method=…&level=…
                       → {"safe_bytes", "safe_bits", "psnr_est", "ssim_est"}
GET  /methods        → list of registered methods

CORS
----
Allows requests from file:// origins and localhost for local development.

Usage
-----
    python -m stegavault.api.server          # port 7777
    python -m stegavault.api.server --port 8080

Or via entry point (after pip install):
    stegavault-api
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from stegavault.core.engine import StegaCore
from stegavault.core.models import SecurityLevel, EmbedMethod
from stegavault.methods.registry import list_methods
from stegavault.analysis import StegAnalyser

log = logging.getLogger("stegavault.api")

_LEVELS = {
    "low":    SecurityLevel.LOW,
    "medium": SecurityLevel.MEDIUM,
    "high":   SecurityLevel.HIGH,
}

_engine   = StegaCore()
_analyser = StegAnalyser()


# ---------------------------------------------------------------------------
# Multipart form parser (stdlib only)
# ---------------------------------------------------------------------------

def _parse_multipart(body: bytes, content_type: str) -> dict[str, Any]:
    """Parse multipart/form-data body. Returns dict of field_name → value."""
    import email
    from email import policy as email_policy

    boundary = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.startswith("boundary="):
            boundary = part[len("boundary="):].strip('"')
            break

    if not boundary:
        return {}

    msg = email.message_from_bytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + body,
        policy=email_policy.compat32,
    )

    result: dict[str, Any] = {}
    for part in msg.get_payload():
        if not hasattr(part, 'get_param'):
            continue
        name = part.get_param("name", header="content-disposition")
        if name is None:
            continue
        filename = part.get_param("filename", header="content-disposition")
        payload  = part.get_payload(decode=True)
        if filename:
            result[name] = {"filename": filename, "data": payload}
        else:
            result[name] = payload.decode("utf-8", errors="replace") if payload else ""

    return result


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

class StegaVaultHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt: str, *args: Any) -> None:
        log.info(fmt % args)

    def _cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin",  "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self) -> None:
        self.send_response(200)
        self._cors_headers()
        self.end_headers()

    def _json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _error(self, msg: str, status: int = 400) -> None:
        self._json({"error": msg}, status)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length else b""

    # ------------------------------------------------------------------
    # GET handlers
    # ------------------------------------------------------------------

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path   = parsed.path.rstrip("/")

        if path == "/health":
            self._json({"status": "ok", "version": "0.1.0"})

        elif path == "/methods":
            self._json(list_methods())

        elif path == "/capacity":
            params = parse_qs(parsed.query)
            carrier_b64 = params.get("carrier_b64", [None])[0]
            method      = params.get("method",      ["adaptive_lsb"])[0]
            level       = params.get("level",       ["medium"])[0]
            if not carrier_b64:
                return self._error("carrier_b64 required")
            try:
                carrier_bytes = base64.b64decode(carrier_b64)
                report = _engine.estimate_capacity(
                    carrier_bytes, method=method,
                    security_level=_LEVELS.get(level, SecurityLevel.MEDIUM),
                )
                self._json({
                    "safe_bytes":  report.safe_bytes,
                    "safe_bits":   report.safe_bits,
                    "max_bits":    report.max_bits,
                    "psnr_est":    report.psnr_estimate_db,
                    "ssim_est":    report.ssim_estimate,
                    "notes":       report.notes,
                })
            except Exception as exc:
                self._error(str(exc))
        else:
            self._error("Not found", 404)

    # ------------------------------------------------------------------
    # POST handlers
    # ------------------------------------------------------------------

    def do_POST(self) -> None:
        path   = self.path.rstrip("/")
        body   = self._read_body()
        ctype  = self.headers.get("Content-Type", "")

        if "multipart/form-data" in ctype:
            fields = _parse_multipart(body, ctype)
        else:
            try:
                fields = json.loads(body) if body else {}
            except Exception:
                fields = {}

        if path == "/embed":
            self._handle_embed(fields)
        elif path == "/extract":
            self._handle_extract(fields)
        elif path == "/analyse":
            self._handle_analyse(fields)
        else:
            self._error("Not found", 404)

    def _handle_embed(self, fields: dict) -> None:
        try:
            carrier_info = fields.get("carrier", {})
            payload_info = fields.get("payload", {})
            if not carrier_info or not payload_info:
                return self._error("carrier and payload files required")

            carrier_bytes = carrier_info["data"] if isinstance(carrier_info, dict) else b""
            payload_bytes = payload_info["data"] if isinstance(payload_info, dict) else b""
            method   = fields.get("method",   "adaptive_lsb")
            password = fields.get("password", "")
            level    = _LEVELS.get(fields.get("level", "medium"), SecurityLevel.MEDIUM)

            result = _engine.embed(
                carrier_bytes, payload_bytes,
                method=method, password=password, security_level=level,
            )

            stego_b64 = base64.b64encode(result.stego_bytes).decode()
            self._json({
                "psnr_db":      result.psnr_db,
                "ssim":         result.ssim,
                "payload_bits": result.payload_bits,
                "method":       result.method.value,
                "stego_b64":    stego_b64,
            })
        except Exception as exc:
            log.exception("Embed error")
            self._error(str(exc))

    def _handle_extract(self, fields: dict) -> None:
        try:
            stego_info = fields.get("stego", {})
            if not stego_info:
                return self._error("stego file required")

            stego_bytes = stego_info["data"] if isinstance(stego_info, dict) else b""
            method   = fields.get("method",   "adaptive_lsb")
            password = fields.get("password", "")
            level    = _LEVELS.get(fields.get("level", "medium"), SecurityLevel.MEDIUM)

            result = _engine.extract(stego_bytes, method=method,
                                     password=password, security_level=level)

            payload_b64 = base64.b64encode(result.payload).decode()
            try:
                text_preview = result.payload[:500].decode("utf-8")
            except UnicodeDecodeError:
                text_preview = None

            self._json({
                "size_bytes":    len(result.payload),
                "payload_b64":   payload_b64,
                "text_preview":  text_preview,
                "bits_recovered": result.bits_recovered,
            })
        except Exception as exc:
            log.exception("Extract error")
            self._error(str(exc))

    def _handle_analyse(self, fields: dict) -> None:
        try:
            img_info = fields.get("image", {})
            if not img_info:
                return self._error("image file required")

            img_bytes = img_info["data"] if isinstance(img_info, dict) else b""
            pil_img   = Image.open(io.BytesIO(img_bytes))
            image     = np.array(pil_img, dtype=np.uint8)

            bundle = _analyser.analyse(image, Path(img_info.get("filename", "image.png")))

            self._json({
                "verdict":     bundle.overall_verdict,
                "confidence":  bundle.overall_confidence,
                "detectors":   [
                    {
                        "name":      r.detector,
                        "triggered": r.triggered,
                        "confidence": r.confidence,
                        "metric":    r.metric_name,
                        "value":     r.metric_value,
                    }
                    for r in bundle.results
                ],
                "metrics":     bundle.metrics,
                "estimated_payload_bytes": bundle.estimated_payload_bytes,
            })
        except Exception as exc:
            log.exception("Analyse error")
            self._error(str(exc))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_server(port: int = 7777) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [StegaVault API] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    server = HTTPServer(("127.0.0.1", port), StegaVaultHandler)
    log.info("StegaVault API server listening on http://127.0.0.1:%d", port)
    log.info("Open stegavault-web/index.html in your browser to use the Web UI.")
    log.info("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Server stopped.")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="StegaVault local API server")
    parser.add_argument("--port", type=int, default=7777)
    args = parser.parse_args()
    run_server(args.port)
