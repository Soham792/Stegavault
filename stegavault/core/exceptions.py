"""
stegavault.core.exceptions
--------------------------
All custom exceptions raised by StegaVault.  Import from here so callers
have a single, stable import path.
"""

from __future__ import annotations


class StegaVaultError(Exception):
    """Base class for all StegaVault exceptions."""


class CapacityError(StegaVaultError):
    """Raised when the payload is too large for the chosen carrier + method."""

    def __init__(self, needed: int, available: int, method: str) -> None:
        self.needed = needed
        self.available = available
        self.method = method
        super().__init__(
            f"[{method}] Payload needs {needed} bits but carrier only holds "
            f"{available} bits at the requested security level."
        )


class ExtractionError(StegaVaultError):
    """Raised when extraction fails (wrong key, corrupt stego, wrong method)."""


class UnsupportedFormatError(StegaVaultError):
    """Raised for unsupported file formats or method/carrier combinations."""


class CryptoError(StegaVaultError):
    """Raised when encryption or decryption fails (e.g. bad MAC tag)."""


class SteganalysisError(StegaVaultError):
    """Raised when a steganalysis routine encounters an internal error."""


class AIBackendError(StegaVaultError):
    """Raised when all AI backends are unavailable or return bad responses."""


class PluginError(StegaVaultError):
    """Raised when a plugin fails to load or execute."""
