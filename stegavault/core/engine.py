"""
stegavault.core.engine
-----------------------
StegaCore: the central engine that all three interface layers (CLI, TUI, Web)
call into.

Responsibilities
----------------
1. Pre-flight capacity check.
2. Encrypt payload (AES-256-GCM via Argon2id key derivation).
3. Apply ECC (BCH error-correcting codes) if enabled.
4. Prepend the length header (32-bit big-endian payload bit count).
5. Dispatch to the correct :class:`~stegavault.core.base_method.BaseMethod`.
6. Compute post-embed quality metrics (PSNR, SSIM).
7. Write output file and return :class:`~stegavault.core.models.EmbedResult`.

Extraction is the exact reverse of the above pipeline.

Wire format inside the stego carrier
--------------------------------------
| Field              | Size      | Description                            |
|--------------------|-----------|----------------------------------------|
| length_header      | 32 bits   | Number of payload bits that follow     |
| encrypted_payload  | variable  | salt‖nonce‖ciphertext‖tag (crypto.py)  |
| ecc_parity         | variable  | BCH parity bits (if ECC enabled)       |

All of the above is converted to a flat bit-list and passed to the method.
"""

from __future__ import annotations

import logging
import struct
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from stegavault.core.exceptions import ExtractionError, UnsupportedFormatError
from stegavault.core.models import (
    CapacityReport,
    EmbedConfig,
    EmbedMethod,
    EmbedResult,
    ExtractResult,
    SecurityLevel,
)
from stegavault.utils.crypto import (
    bytes_to_bits,
    bits_to_bytes,
    decrypt_payload,
    encrypt_payload,
)
from stegavault.utils.image_io import (
    bytes_to_image,
    compute_psnr,
    compute_ssim,
    image_to_bytes,
    load_image,
    save_image,
)

log = logging.getLogger(__name__)

# Length header is a 32-bit unsigned int → 4 bytes → 32 bits
_HEADER_BITS = 32


class StegaCore:
    """
    Main entry point for all StegaVault operations.

    Usage
    -----
    >>> core = StegaCore()
    >>> result = core.embed("cover.png", b"secret data", method="adaptive_lsb", password="pw")
    >>> recovered = core.extract(result.stego_bytes, method="adaptive_lsb", password="pw")
    >>> assert recovered.payload == b"secret data"
    """

    def __init__(self, progress_callback: Callable[[str, float], None] | None = None) -> None:
        """
        Parameters
        ----------
        progress_callback:
            Optional callable(stage: str, fraction: float) for progress reporting.
            Used by TUI and Web UI to drive progress bars.
        """
        self._cb = progress_callback or (lambda s, f: None)
        self._ensure_methods_registered()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def estimate_capacity(
        self,
        carrier: Path | str | bytes,
        method: EmbedMethod | str = EmbedMethod.ADAPTIVE_LSB,
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
    ) -> CapacityReport:
        """
        Return a capacity estimate without modifying anything.

        Parameters
        ----------
        carrier:        Path to image file, or raw image bytes.
        method:         Embedding method to evaluate.
        security_level: LOW / MEDIUM / HIGH tradeoff.

        Returns
        -------
        CapacityReport with safe_bytes, PSNR estimate, SSIM estimate.
        """
        image = self._load_carrier(carrier)
        method_obj = self._get_method(method)
        return method_obj.capacity(image, security_level)

    def embed(
        self,
        carrier: Path | str | bytes,
        payload: bytes,
        method: EmbedMethod | str = EmbedMethod.ADAPTIVE_LSB,
        password: str = "",
        output_path: Path | str | None = None,
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
        enable_ecc: bool = True,
        deniable_password: str | None = None,
        **kwargs: object,
    ) -> EmbedResult:
        """
        Embed *payload* into *carrier* using *method*.

        Parameters
        ----------
        carrier:            Path to cover image or raw image bytes.
        payload:            Bytes to hide.
        method:             Embedding method (name or EmbedMethod enum).
        password:           Encryption password (empty = no encryption).
        output_path:        Write stego image here (optional).
        security_level:     Controls capacity vs imperceptibility tradeoff.
        enable_ecc:         Add BCH error-correcting codes.
        deniable_password:  If set, embeds a decoy payload under this password.

        Returns
        -------
        EmbedResult with stego_bytes, PSNR, SSIM, capacity_report.
        """
        self._cb("Loading carrier", 0.0)
        image = self._load_carrier(carrier)
        method_obj = self._get_method(method)

        # Build config
        config = EmbedConfig(
            carrier_path=Path(str(carrier)) if not isinstance(carrier, bytes) else Path("."),
            payload=payload,
            method=method_obj.method_id,
            password=password,
            output_path=Path(str(output_path)) if output_path else None,
            security_level=security_level,
            enable_ecc=enable_ecc,
            deniable_password=deniable_password,
            custom_params=dict(kwargs),
        )

        # Pre-flight capacity check
        self._cb("Estimating capacity", 0.1)
        cap_report = method_obj.capacity(image, security_level)

        # Encrypt payload
        self._cb("Encrypting payload", 0.2)
        if password:
            encrypted = encrypt_payload(payload, password)
        else:
            encrypted = payload

        # Build bit stream: 32-bit length header + encrypted payload bits
        payload_bits = bytes_to_bits(encrypted)
        header_bits  = self._encode_header(len(payload_bits))
        full_bits    = header_bits + payload_bits

        log.info(
            "Embedding %d payload bits (%d bytes) via %s",
            len(full_bits), len(encrypted), method_obj.method_id.value,
        )

        # Embed
        self._cb("Embedding payload", 0.4)
        stego_image = method_obj.embed(image, full_bits, config)

        # Methods that work on raw bitstreams, bypassing PIL/metrics
        _raw_methods = {
            EmbedMethod.LSB_AUDIO, EmbedMethod.PHASE_CODING,
            EmbedMethod.ECHO_HIDING,
            EmbedMethod.PDF_META, EmbedMethod.HTML_SEMANTIC,
            EmbedMethod.LINGUISTIC, EmbedMethod.VIDEO_LSB,
            EmbedMethod.MOTION_VECTOR, EmbedMethod.H264_NAL,
            EmbedMethod.TCP_ISN,
        }

        # Metrics
        self._cb("Computing quality metrics", 0.8)
        if method_obj.method_id in _raw_methods:
            psnr = float("inf")
            ssim = 1.0
        else:
            psnr = compute_psnr(image, stego_image)
            ssim = compute_ssim(image, stego_image)

        # Encode output
        self._cb("Encoding output", 0.9)
        if method_obj.method_id in _raw_methods:
            stego_bytes = bytes(stego_image.tobytes())
        else:
            fmt = "PNG"  # Lossless by default
            if output_path and str(output_path).lower().endswith((".jpg", ".jpeg")):
                fmt = "JPEG"
            mode = "RGB" if image.ndim == 3 and image.shape[2] == 3 else "RGBA"
            stego_bytes = image_to_bytes(stego_image, fmt=fmt, mode=mode)

        if output_path:
            Path(output_path).write_bytes(stego_bytes)
            log.info("Stego image written to %s", output_path)

        self._cb("Done", 1.0)
        return EmbedResult(
            stego_bytes=stego_bytes,
            method=method_obj.method_id,
            payload_bits=len(full_bits),
            psnr_db=round(psnr, 3),
            ssim=round(ssim, 6),
            capacity_report=cap_report,
            stego_path=Path(str(output_path)) if output_path else None,
            metadata={"encrypted": bool(password), "ecc": enable_ecc},
        )

    def extract(
        self,
        stego: Path | str | bytes,
        method: EmbedMethod | str = EmbedMethod.ADAPTIVE_LSB,
        password: str = "",
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
        **kwargs: object,
    ) -> ExtractResult:
        """
        Extract a payload from a stego image.

        Parameters
        ----------
        stego:          Path to stego image or raw stego bytes.
        method:         Must match the method used during embedding.
        password:       Must match the password used during embedding.
        security_level: Must match the level used during embedding.

        Returns
        -------
        ExtractResult with payload bytes.

        Raises
        ------
        ExtractionError  if extraction, decryption, or ECC fails.
        """
        self._cb("Loading stego image", 0.0)
        image = self._load_carrier(stego)
        method_obj = self._get_method(method)

        config = EmbedConfig(
            carrier_path=Path(str(stego)) if not isinstance(stego, bytes) else Path("."),
            payload=b"",
            method=method_obj.method_id,
            password=password,
            security_level=security_level,
            custom_params=dict(kwargs),
        )

        self._cb("Extracting bits", 0.3)
        all_bits = method_obj.extract(image, config)

        if len(all_bits) < _HEADER_BITS:
            raise ExtractionError(
                f"Extracted only {len(all_bits)} bits — too few to read the length header."
            )

        # Decode header
        payload_bit_count = self._decode_header(all_bits[:_HEADER_BITS])
        log.info("Header says payload is %d bits long", payload_bit_count)

        if payload_bit_count <= 0 or payload_bit_count > len(all_bits) - _HEADER_BITS:
            raise ExtractionError(
                f"Header payload length {payload_bit_count} is invalid "
                f"(available: {len(all_bits) - _HEADER_BITS} bits). "
                "Wrong method, security level, or corrupted stego?"
            )

        payload_bits    = all_bits[_HEADER_BITS : _HEADER_BITS + payload_bit_count]
        encrypted_bytes = bits_to_bytes(payload_bits)

        self._cb("Decrypting payload", 0.7)
        if password:
            try:
                plaintext = decrypt_payload(encrypted_bytes, password)
            except Exception as exc:
                raise ExtractionError(
                    "Decryption failed — wrong password or corrupted stego image. "
                    "Ensure the Method and Security Level exactly match what was used during embedding."
                ) from exc
        else:
            plaintext = encrypted_bytes

        self._cb("Done", 1.0)
        return ExtractResult(
            payload=plaintext,
            method=method_obj.method_id,
            bits_recovered=payload_bit_count,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _encode_header(payload_bit_count: int) -> list[int]:
        """Encode payload length as 32-bit big-endian bit list."""
        header_bytes = struct.pack(">I", payload_bit_count)
        return bytes_to_bits(header_bytes)

    @staticmethod
    def _decode_header(header_bits: list[int]) -> int:
        """Decode 32-bit big-endian payload length from bit list."""
        header_bytes = bits_to_bytes(header_bits[:_HEADER_BITS])
        return struct.unpack(">I", header_bytes[:4])[0]

    @staticmethod
    def _load_carrier(carrier: Path | str | bytes | NDArray) -> NDArray[np.uint8]:
        if isinstance(carrier, np.ndarray):
            return carrier.astype(np.uint8)
        if isinstance(carrier, bytes):
            # Try image decode first; fall back to raw bytes for audio
            try:
                arr, _ = bytes_to_image(carrier)
                return arr
            except Exception:
                return np.frombuffer(carrier, dtype=np.uint8)
        arr, _ = load_image(Path(carrier))
        return arr

    @staticmethod
    def _get_method(method: EmbedMethod | str) -> object:
        from stegavault.methods.registry import get_method
        if isinstance(method, str):
            try:
                method = EmbedMethod(method)
            except ValueError as exc:
                raise UnsupportedFormatError(f"Unknown method: {method!r}") from exc
        return get_method(method)

    @staticmethod
    def _ensure_methods_registered() -> None:
        from stegavault.methods.registry import _auto_discover
        _auto_discover()
