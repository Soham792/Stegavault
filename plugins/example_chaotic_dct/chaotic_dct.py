"""
plugins/example_chaotic_dct/chaotic_dct.py
-------------------------------------------
ChaoticDCT — Example StegaVault Plugin

Demonstrates the plugin architecture by implementing a fictional steganography
method that uses a chaotic logistic-map sequence to select pixel positions.

This is NOT a production method — it is intentionally simple to serve as a
clean, well-commented template for third-party plugin authors.

How to use this plugin
-----------------------
1. Copy this file (or this directory) into your project.
2. Import and register it before using StegaCore:

    from plugins.example_chaotic_dct.chaotic_dct import ChaoticDCTMethod
    # Registration happens automatically via the @register_method decorator
    # as long as this module is imported.

3. Then use it like any built-in method:

    from stegavault.core.engine import StegaCore
    core = StegaCore()
    result = core.embed("cover.png", b"secret", method="chaotic_dct", password="key")

Plugin API contract
-------------------
Your class must:
  1. Subclass `stegavault.core.base_method.BaseMethod`
  2. Set `method_id` to an `EmbedMethod` value (or a new string for custom IDs)
  3. Implement `capacity(image, security_level) -> CapacityReport`
  4. Implement `embed(image, payload_bits, config) -> NDArray[uint8]`
  5. Implement `extract(image, config) -> list[int]`
  6. Decorate with `@register_method`

Algorithm (ChaoticDCT)
-----------------------
Uses the logistic map x_{n+1} = r * x_n * (1 - x_n) with r=3.9999
seeded from the SHA-256 hash of the password. The chaotic sequence
selects pixel positions deterministically without external entropy.

Embeds bits as pixel LSBs in the green channel.
"""

from __future__ import annotations

import hashlib

import numpy as np
from numpy.typing import NDArray

# ── StegaVault imports ──────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from stegavault.core.base_method import BaseMethod
from stegavault.core.models import (
    CapacityReport,
    EmbedConfig,
    EmbedMethod,
    SecurityLevel,
)
from stegavault.methods.registry import register_method

# ---------------------------------------------------------------------------
# Logistic-map chaotic sequence generator
# ---------------------------------------------------------------------------

def _chaotic_sequence(password: str, length: int) -> list[float]:
    """
    Generate *length* values in (0, 1) using the logistic map.

    The initial condition x0 is derived from the SHA-256 hash of the
    password — deterministic and sensitive to password changes.
    """
    digest = hashlib.sha256(password.encode() + b"chaotic").digest()
    x = int.from_bytes(digest[:4], "big") / (2**32)   # x0 ∈ (0, 1)
    x = max(0.001, min(0.999, x))                      # avoid fixed points
    r = 3.9999                                           # chaotic regime
    seq: list[float] = []
    for _ in range(length + 500):                        # discard transient
        x = r * x * (1.0 - x)
    for _ in range(length):
        x = r * x * (1.0 - x)
        seq.append(x)
    return seq


def _chaotic_pixel_order(
    password: str,
    h: int,
    w: int,
    n_bits: int,
) -> list[tuple[int, int]]:
    """
    Return *n_bits* unique (row, col) pixel positions ordered by the
    chaotic sequence value (ascending — lowest chaos value = first pixel).
    """
    seq = _chaotic_sequence(password, h * w)
    indexed = sorted(range(h * w), key=lambda i: seq[i])
    positions = [(i // w, i % w) for i in indexed[:n_bits]]
    return positions


# ---------------------------------------------------------------------------
# Plugin method class
# ---------------------------------------------------------------------------

_CAPACITY_FRACTIONS = {
    SecurityLevel.LOW:    0.50,
    SecurityLevel.MEDIUM: 0.25,
    SecurityLevel.HIGH:   0.10,
}


@register_method
class ChaoticDCTMethod(BaseMethod):
    """
    ChaoticDCT — Example plugin using logistic-map pixel selection.

    This is a template/demo method. For production security use the
    built-in HILL cost function method instead.
    """

    # Required: must match an EmbedMethod value or be a string (custom IDs
    # require adding a new entry to the EmbedMethod enum).
    # Here we repurpose MATRIX_F5 as a demo (a real plugin would add its own enum value).
    method_id    = EmbedMethod.MATRIX_F5
    display_name = "ChaoticDCT (Example Plugin)"
    description  = (
        "Demo plugin: selects pixel positions using a logistic-map chaotic sequence "
        "seeded from the password. Embeds bits as green-channel LSBs. "
        "This is a TEMPLATE — not for production use."
    )
    supported_carriers = frozenset({"png", "bmp", "tiff"})

    # ------------------------------------------------------------------
    # capacity
    # ------------------------------------------------------------------

    def capacity(
        self,
        image: NDArray[np.uint8],
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
    ) -> CapacityReport:
        h, w = image.shape[:2]
        total_pixels = h * w
        frac      = _CAPACITY_FRACTIONS[security_level]
        safe_bits = int(total_pixels * frac)
        max_bits  = int(total_pixels * _CAPACITY_FRACTIONS[SecurityLevel.LOW])

        return CapacityReport(
            method=self.method_id,
            max_bits=max_bits,
            safe_bits=safe_bits,
            security_level=security_level,
            psnr_estimate_db=44.0,
            ssim_estimate=0.994,
            notes=[
                "ChaoticDCT is an EXAMPLE PLUGIN — do not use in production.",
                "Pixel order is determined by a logistic-map chaotic sequence.",
                "Use hill_cost or adaptive_lsb for real security requirements.",
            ],
        )

    # ------------------------------------------------------------------
    # embed
    # ------------------------------------------------------------------

    def embed(
        self,
        image: NDArray[np.uint8],
        payload_bits: list[int],
        config: EmbedConfig,
    ) -> NDArray[np.uint8]:
        h, w = image.shape[:2]
        cap  = self.capacity(image, config.security_level)
        self._validate_capacity(payload_bits, cap)

        stego     = image.copy()
        positions = _chaotic_pixel_order(config.password, h, w, len(payload_bits))

        for bit, (row, col) in zip(payload_bits, positions):
            if stego.ndim == 3:
                v = int(stego[row, col, 1])           # green channel
                stego[row, col, 1] = np.uint8((v & ~1) | bit)
            else:
                v = int(stego[row, col])
                stego[row, col] = np.uint8((v & ~1) | bit)

        return stego

    # ------------------------------------------------------------------
    # extract
    # ------------------------------------------------------------------

    def extract(
        self,
        image: NDArray[np.uint8],
        config: EmbedConfig,
    ) -> list[int]:
        h, w = image.shape[:2]
        cap  = self.capacity(image, config.security_level)
        positions = _chaotic_pixel_order(config.password, h, w, cap.safe_bits)

        bits: list[int] = []
        for row, col in positions:
            if image.ndim == 3:
                bits.append(int(image[row, col, 1]) & 1)
            else:
                bits.append(int(image[row, col]) & 1)

        return bits


# ---------------------------------------------------------------------------
# Self-test (run this file directly to verify the plugin works)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import io
    from PIL import Image

    print("ChaoticDCT plugin self-test…")

    # Create a small test image
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    img_bytes = buf.getvalue()

    from stegavault.core.engine import StegaCore
    engine = StegaCore()

    payload = b"Hello from ChaoticDCT plugin!"
    result  = engine.embed(img_bytes, payload, method="matrix_f5", password="test_pw")
    print(f"  Embedded {len(payload)} bytes. PSNR={result.psnr_db:.2f} dB")

    extracted = engine.extract(result.stego_bytes, method="matrix_f5", password="test_pw")
    recovered  = extracted.payload[:len(payload)]
    ok = recovered == payload
    print(f"  Extracted: {recovered}")
    print(f"  {'✓ PASS' if ok else '✗ FAIL'}")
