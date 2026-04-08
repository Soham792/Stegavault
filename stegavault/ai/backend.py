"""
stegavault.ai.backend
----------------------
Pluggable AI backend with automatic fallback chain.

Priority order
--------------
1. Ollama (local, fully offline, privacy-first)
2. Groq   (free cloud API, fast, requires internet + API key)
3. Gemini (free cloud API, 1M tokens/day, requires API key)
4. Rule-based report generator (always works, no AI needed)

Configuration
-------------
Set environment variables (or pass keys to StegaAI directly):

    OLLAMA_HOST=http://localhost:11434       # default
    OLLAMA_MODEL=deepseek-r1:7b             # recommended for 6-8GB VRAM
    GROQ_API_KEY=gsk_...
    GROQ_MODEL=llama-3.3-70b-versatile      # default free-tier model
    GEMINI_API_KEY=AIza...
    GEMINI_MODEL=gemini-1.5-flash           # generous free tier

Usage
-----
>>> from stegavault.ai.backend import StegaAI
>>> ai = StegaAI()
>>> report = ai.generate_forensic_report(analysis_result)
>>> print(ai.active_backend)  # shows which backend was used
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import httpx
from dotenv import load_dotenv

from stegavault.core.exceptions import AIBackendError
from stegavault.core.models import AnalysisReport

log = logging.getLogger(__name__)

# Load environment variables from .env if present
load_dotenv()

_OLLAMA_HOST    = os.getenv("OLLAMA_HOST",   "http://localhost:11434")
_OLLAMA_MODEL   = os.getenv("OLLAMA_MODEL",  "deepseek-r1:7b")
_GROQ_KEY       = os.getenv("GROQ_API_KEY",  "")
_GROQ_MODEL     = os.getenv("GROQ_MODEL",    "llama-3.3-70b-versatile")
_GEMINI_KEY     = os.getenv("GEMINI_API_KEY", "")
_GEMINI_MODEL   = os.getenv("GEMINI_MODEL",   "gemini-1.5-flash")

_TIMEOUT = 30.0   # seconds


# ---------------------------------------------------------------------------
# Backend implementations
# ---------------------------------------------------------------------------

@dataclass
class BackendResult:
    text: str
    backend_name: str
    model: str
    latency_ms: float


def _call_ollama(prompt: str) -> BackendResult:
    """Call local Ollama instance."""
    url = f"{_OLLAMA_HOST}/api/generate"
    t0 = time.monotonic()
    resp = httpx.post(
        url,
        json={"model": _OLLAMA_MODEL, "prompt": prompt, "stream": False},
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    return BackendResult(
        text=data.get("response", ""),
        backend_name="ollama",
        model=_OLLAMA_MODEL,
        latency_ms=(time.monotonic() - t0) * 1000,
    )


def _call_groq(prompt: str, api_key: str) -> BackendResult:
    """Call Groq cloud API (OpenAI-compatible)."""
    url = "https://api.groq.com/openai/v1/chat/completions"
    t0 = time.monotonic()
    resp = httpx.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": _GROQ_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
            "temperature": 0.3,
        },
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["message"]["content"]
    return BackendResult(
        text=text,
        backend_name="groq",
        model=_GROQ_MODEL,
        latency_ms=(time.monotonic() - t0) * 1000,
    )


def _call_gemini(prompt: str, api_key: str) -> BackendResult:
    """Call Google Gemini API."""
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{_GEMINI_MODEL}:generateContent?key={api_key}"
    )
    t0 = time.monotonic()
    resp = httpx.post(
        url,
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return BackendResult(
        text=text,
        backend_name="gemini",
        model=_GEMINI_MODEL,
        latency_ms=(time.monotonic() - t0) * 1000,
    )


def _rule_based_report(analysis: AnalysisReport) -> BackendResult:
    """
    Deterministic rule-based report generator.
    Always works — no API key, no internet, no model.
    """
    verdict_desc = {
        "CLEAN":           "No evidence of steganographic content was detected.",
        "SUSPICIOUS":      "Statistical anomalies suggest possible hidden content.",
        "STEGO_DETECTED":  "Strong indicators of steganographic content detected.",
    }.get(analysis.verdict, "Verdict unknown.")

    methods_str = (
        ", ".join(analysis.methods_triggered)
        if analysis.methods_triggered
        else "none"
    )

    metrics_str = "\n".join(
        f"  • {k}: {v:.4f}" for k, v in analysis.metrics.items()
    )

    report = f"""STEGAVAULT FORENSIC ANALYSIS REPORT
====================================
File:       {analysis.file_path.name}
Verdict:    {analysis.verdict}
Confidence: {analysis.confidence:.1%}

SUMMARY
-------
{verdict_desc}

DETECTORS TRIGGERED
-------------------
{methods_str}

METRIC VALUES
-------------
{metrics_str if metrics_str else "  (no metrics computed)"}

INTERPRETATION
--------------
"""
    if analysis.confidence > 0.8:
        report += (
            "The confidence level is HIGH.  This file should be treated as "
            "containing hidden data.  Further investigation with targeted "
            "extraction tools is recommended."
        )
    elif analysis.confidence > 0.4:
        report += (
            "The confidence level is MODERATE.  Statistical anomalies are "
            "present but may result from image processing artefacts.  "
            "Manual review is advisable."
        )
    else:
        report += (
            "The confidence level is LOW.  The file appears statistically "
            "normal.  No further action is required unless other intelligence "
            "suggests hidden content."
        )

    return BackendResult(
        text=report,
        backend_name="rule_based",
        model="deterministic",
        latency_ms=0.0,
    )


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_FORENSIC_PROMPT_TEMPLATE = """You are a digital forensics expert specialising in steganography detection.

Analyse the following StegaVault steganalysis results and produce a clear, professional
forensic report.  The report should:
- State the verdict and confidence in plain English
- Explain what each triggered detector means
- Interpret the metric values in context
- Give a practical recommendation for the investigator

Analysis results:
{analysis_json}

Write the report now. Be precise, concise, and avoid speculation beyond the data."""


# ---------------------------------------------------------------------------
# Main StegaAI class
# ---------------------------------------------------------------------------

class StegaAI:
    """
    Pluggable AI backend for StegaVault.

    Tries backends in order: Ollama → Groq → Gemini → rule-based.
    Falls back automatically on connection errors or missing keys.

    Attributes
    ----------
    active_backend : str
        Name of the backend used for the last successful call.
    """

    def __init__(
        self,
        groq_api_key: str = _GROQ_KEY,
        gemini_api_key: str = _GEMINI_KEY,
        ollama_host: str = _OLLAMA_HOST,
        preferred_backend: str = "auto",
    ) -> None:
        self._groq_key    = groq_api_key
        self._gemini_key  = gemini_api_key
        self._ollama_host = ollama_host
        self._preferred   = preferred_backend
        self.active_backend: str = "none"

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def generate_forensic_report(self, analysis: AnalysisReport) -> str:
        """
        Generate a natural-language forensic report for *analysis*.

        Tries AI backends in order; falls back to rule-based if all fail.

        Returns
        -------
        Report text as a string.
        """
        prompt = _FORENSIC_PROMPT_TEMPLATE.format(
            analysis_json=json.dumps(
                {
                    "file":             str(analysis.file_path),
                    "verdict":          analysis.verdict,
                    "confidence":       analysis.confidence,
                    "methods_triggered": analysis.methods_triggered,
                    "metrics":          analysis.metrics,
                },
                indent=2,
            )
        )
        result = self._call_with_fallback(prompt, analysis)
        self.active_backend = result.backend_name
        log.info(
            "AI report generated via %s/%s in %.0fms",
            result.backend_name, result.model, result.latency_ms,
        )
        return result.text

    def complete(self, prompt: str) -> str:
        """
        General-purpose completion endpoint.
        Used by the linguistic steganography module and covertext generation.
        """
        result = self._call_with_fallback(prompt, analysis=None)
        self.active_backend = result.backend_name
        return result.text

    def health_check(self) -> dict[str, bool]:
        """
        Check which backends are currently reachable.

        Returns
        -------
        dict mapping backend name → available (bool).
        """
        results: dict[str, bool] = {}

        # Ollama
        try:
            r = httpx.get(f"{self._ollama_host}/api/tags", timeout=3.0)
            results["ollama"] = r.status_code == 200
        except Exception:
            results["ollama"] = False

        # Groq
        results["groq"] = bool(self._groq_key)

        # Gemini
        results["gemini"] = bool(self._gemini_key)

        # Rule-based always works
        results["rule_based"] = True

        return results

    # ------------------------------------------------------------------
    # Internal fallback chain
    # ------------------------------------------------------------------

    def _call_with_fallback(
        self,
        prompt: str,
        analysis: AnalysisReport | None,
    ) -> BackendResult:
        """Try each backend in order, falling back on any error."""

        backends = self._build_backend_order()

        for backend_name in backends:
            try:
                if backend_name == "ollama":
                    return _call_ollama(prompt)
                elif backend_name == "groq" and self._groq_key:
                    return _call_groq(prompt, self._groq_key)
                elif backend_name == "gemini" and self._gemini_key:
                    return _call_gemini(prompt, self._gemini_key)
                elif backend_name == "rule_based" and analysis is not None:
                    return _rule_based_report(analysis)
            except Exception as exc:
                log.warning("Backend %r failed: %s — trying next.", backend_name, exc)

        # If we get here, even rule-based wasn't available (shouldn't happen)
        if analysis is not None:
            return _rule_based_report(analysis)

        raise AIBackendError(
            "All AI backends failed and no rule-based fallback is available "
            "for this prompt type.  Check your API keys and Ollama status."
        )

    def _build_backend_order(self) -> list[str]:
        """Return the list of backends to try in priority order."""
        if self._preferred != "auto":
            # User forced a specific backend; still add rule_based as final fallback
            return [self._preferred, "rule_based"]
        return ["ollama", "groq", "gemini", "rule_based"]
