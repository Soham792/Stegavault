"""
StegaVault — Research-Grade Steganography Toolkit
==================================================

A unified platform for steganographic embedding, steganalysis, and
digital forensics, designed for academic research and professional use.

Architecture
------------
stegavault/
├── core/           Base classes, capacity estimators, codec pipeline
├── methods/        Embedding method implementations (spatial, freq, audio…)
├── analysis/       Steganalysis detectors and metric computation
├── ai/             Pluggable AI backend (Ollama → Groq → Gemini → rule-based)
├── cli/            Click-based command-line interface
├── tui/            Textual terminal UI
└── utils/          Crypto helpers, image I/O, report generation

Quick start
-----------
>>> from stegavault.core import StegaCore
>>> core = StegaCore()
>>> stego = core.embed("cover.png", b"secret", method="adaptive_lsb", password="key")
>>> recovered = core.extract(stego, password="key")
>>> assert recovered == b"secret"
"""

__version__ = "0.1.0"
__author__ = "Manglam Jaiswal"
__license__ = "MIT"

from stegavault.core.engine import StegaCore
from stegavault.core.exceptions import (
    StegaVaultError,
    CapacityError,
    ExtractionError,
    UnsupportedFormatError,
)

__all__ = [
    "StegaCore",
    "StegaVaultError",
    "CapacityError",
    "ExtractionError",
    "UnsupportedFormatError",
]
