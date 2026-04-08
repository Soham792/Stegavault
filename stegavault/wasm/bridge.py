"""
stegavault.wasm
----------------
WebAssembly / Pyodide deployment bridge for StegaVault.

Overview
--------
Pyodide (https://pyodide.org) compiles CPython 3.11 to WebAssembly (WASM)
and runs in a browser Worker thread, allowing full Python execution client-side.

This module provides:
1. A JavaScript/Pyodide bootstrap loader (`pyodide_loader.html`) that loads
   Pyodide + StegaVault in a Web Worker.
2. A Python-side `WasmBridge` class that wraps `StegaCore` with browser-
   compatible JSON serialisation (no file system paths, bytes as base64).
3. `pyodide_setup.py` — a one-shot script that pre-packages StegaVault for
   Pyodide using `micropip`.

Browser architecture
--------------------

    Browser Main Thread
        ↕ postMessage
    Web Worker (Pyodide runtime)
        ↕ Python call
    WasmBridge → StegaCore → method.embed/extract
        ↕ bytes → base64
    JSON response → postMessage → Main Thread

Security model
--------------
- All processing is client-side.  No data leaves the browser.
- The AES-256-GCM encryption layer still applies.
- Passwords never leave the browser tab.

Usage (browser, inside a Web Worker)
--------------------------------------
    // Load Pyodide
    importScripts('https://cdn.jsdelivr.net/pyodide/v0.25.1/full/pyodide.js');

    let pyodide = await loadPyodide();
    await pyodide.loadPackage(['numpy', 'scipy', 'pillow', 'pycryptodome']);
    await pyodide.loadPackage('micropip');
    const micropip = pyodide.pyimport('micropip');
    // Install StegaVault wheel (build first with `python -m build`)
    await micropip.install('./stegavault-0.1.0-py3-none-any.whl');

    pyodide.runPython(`
        from stegavault.wasm import WasmBridge
        bridge = WasmBridge()
    `);

    // Embed
    const request = {
        action: 'embed',
        carrier_b64: btoa(String.fromCharCode(...carrierBytes)),
        payload_b64: btoa(String.fromCharCode(...payloadBytes)),
        method: 'adaptive_lsb',
        password: 'my_password',
        level: 'medium'
    };
    const result = JSON.parse(pyodide.runPython(`bridge.handle_json('${JSON.stringify(request)}')`));
    const stegoBytes = Uint8Array.from(atob(result.stego_b64), c => c.charCodeAt(0));
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

from stegavault.core.engine import StegaCore
from stegavault.core.models import SecurityLevel


_LEVELS = {
    "low":    SecurityLevel.LOW,
    "medium": SecurityLevel.MEDIUM,
    "high":   SecurityLevel.HIGH,
}


class WasmBridge:
    """
    JSON-serialisable bridge between browser JavaScript and StegaCore.

    All binary data is transmitted as base64 strings.  All paths are
    converted to in-memory bytes objects (Pyodide has a virtual filesystem
    but base64 avoids filesystem API differences across browsers).

    Supported actions
    -----------------
    embed    → carrier_b64, payload_b64, method, password, level
    extract  → stego_b64, method, password, level
    capacity → carrier_b64, method, level
    methods  → (no params)
    """

    def __init__(self) -> None:
        self._core = StegaCore()

    def handle_json(self, request_json: str) -> str:
        """
        Process a JSON request and return a JSON response string.

        Parameters
        ----------
        request_json : JSON string with 'action' key and action-specific fields.

        Returns
        -------
        JSON string with result or {'error': '...'}.
        """
        try:
            req = json.loads(request_json)
        except json.JSONDecodeError as exc:
            return json.dumps({"error": f"Invalid JSON: {exc}"})

        action = req.get("action", "")

        try:
            if action == "embed":
                return self._embed(req)
            elif action == "extract":
                return self._extract(req)
            elif action == "capacity":
                return self._capacity(req)
            elif action == "methods":
                return self._methods()
            elif action == "ping":
                return json.dumps({"status": "ok", "python_version": sys.version})
            else:
                return json.dumps({"error": f"Unknown action: {action!r}"})
        except Exception as exc:
            return json.dumps({"error": str(exc)})

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------

    def _embed(self, req: dict) -> str:
        carrier_bytes = base64.b64decode(req["carrier_b64"])
        payload_bytes = base64.b64decode(req["payload_b64"])
        method   = req.get("method",   "adaptive_lsb")
        password = req.get("password", "")
        level    = _LEVELS.get(req.get("level", "medium"), SecurityLevel.MEDIUM)

        result = self._core.embed(
            carrier_bytes, payload_bytes,
            method=method, password=password, security_level=level,
        )
        stego_b64 = base64.b64encode(result.stego_bytes).decode()
        return json.dumps({
            "stego_b64":    stego_b64,
            "psnr_db":      result.psnr_db,
            "ssim":         result.ssim,
            "payload_bits": result.payload_bits,
            "method":       result.method.value,
        })

    def _extract(self, req: dict) -> str:
        stego_bytes = base64.b64decode(req["stego_b64"])
        method   = req.get("method",   "adaptive_lsb")
        password = req.get("password", "")
        level    = _LEVELS.get(req.get("level", "medium"), SecurityLevel.MEDIUM)

        result = self._core.extract(
            stego_bytes, method=method, password=password, security_level=level,
        )
        payload_b64 = base64.b64encode(result.payload).decode()
        try:
            text_preview: str | None = result.payload[:500].decode("utf-8")
        except UnicodeDecodeError:
            text_preview = None

        return json.dumps({
            "payload_b64":   payload_b64,
            "size_bytes":    len(result.payload),
            "text_preview":  text_preview,
            "bits_recovered": result.bits_recovered,
        })

    def _capacity(self, req: dict) -> str:
        carrier_bytes = base64.b64decode(req["carrier_b64"])
        method = req.get("method", "adaptive_lsb")
        level  = _LEVELS.get(req.get("level", "medium"), SecurityLevel.MEDIUM)

        report = self._core.estimate_capacity(carrier_bytes, method=method, security_level=level)
        return json.dumps({
            "safe_bytes":  report.safe_bytes,
            "safe_bits":   report.safe_bits,
            "max_bits":    report.max_bits,
            "psnr_est":    report.psnr_estimate_db,
            "ssim_est":    report.ssim_estimate,
            "notes":       report.notes,
        })

    def _methods(self) -> str:
        from stegavault.methods.registry import list_methods
        return json.dumps(list_methods())
