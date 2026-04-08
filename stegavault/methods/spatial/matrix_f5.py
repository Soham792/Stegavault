"""
stegavault.methods.spatial.matrix_f5
--------------------------------------
F5-style Matrix Encoding Steganography.

Background
----------
Classic LSB replacement modifies one pixel per bit.  Matrix encoding (used in
F5, nsF5, and many modern adaptive methods) solves a Hamming-code parity
equation so that *one change* embeds *k* bits into a (2^k - 1)-pixel codeword.
This reduces the number of pixel modifications by a factor of (2^k - 1) / k,
dramatically improving the embedding efficiency (bits-per-change ratio).

Algorithm — (1, 2^k - 1, k) Hamming matrix embedding
------------------------------------------------------
For each codeword of n = 2^k - 1 pixel LSBs:
1.  Compute the syndrome s = H @ x  (mod 2), where H is the k × n parity
    check matrix of the Hamming code (columns = binary representations of 1..n).
2.  Compute the target syndrome t from k payload bits.
3.  If s == t → no change needed (embedding is "free").
4.  Else → find the column j in H where H[:, j] == (s XOR t), flip bit j.
    At most 1 LSB changed per codeword of n pixels.

This implementation uses k = 3 (n = 7) by default:
    - Payload efficiency: 3 bits per 7 pixels = 0.43 bpp
    - In the worst case only 1 pixel changed per 7 → ~4× fewer changes vs LSB
    - Suitable for PNG / BMP / TIFF lossless carriers

Security properties
-------------------
* Embedding efficiency ≈ 3 bits/change (vs 1 bit/change for LSB)
* Password-seeded PRNG shuffles the pixel order before codeword assignment
* Resistant to straightforward LSB histogram attacks (fewer LSB flips)
* Weaker than HILL against SRM, but stronger than plain LSB

References
----------
* Westfeld, A. (2001). F5 — A steganographic algorithm. Proc. Information
  Hiding (IH), LNCS 2137, 289–302.
* Crandall, R. (1998). Some notes on steganography.
  (Original matrix encoding idea, unpublished.)
* Fridrich, J., & Goljan, M. (2006). Maximizing steganographic embedding
  efficiency by combining Hamming codes and wet paper codes.
  Proc. ACM MM & Security Workshop.
"""

from __future__ import annotations

import hashlib

import numpy as np
from numpy.typing import NDArray

from stegavault.core.base_method import BaseMethod
from stegavault.core.models import (
    CapacityReport,
    EmbedConfig,
    EmbedMethod,
    SecurityLevel,
)
from stegavault.methods.registry import register_method

# Hamming parameter k: bits per codeword
# k=3 → (7,4,3) Hamming: embed 3 bits into 7 pixels, change at most 1
_HAMMING_K = 3
_CODEWORD_LEN = (1 << _HAMMING_K) - 1   # 2^k - 1 = 7

# Capacity fractions per security level
_CAPACITY_FRACTIONS: dict[SecurityLevel, float] = {
    SecurityLevel.LOW:    0.90,
    SecurityLevel.MEDIUM: 0.60,
    SecurityLevel.HIGH:   0.30,
}

# Build H matrix (k × n): columns are binary representations of 1..n
def _build_H(k: int) -> NDArray[np.int32]:
    """Parity check matrix for (2^k - 1, 2^k - 1 - k, 3) Hamming code."""
    n = (1 << k) - 1
    H = np.zeros((k, n), dtype=np.int32)
    for col, val in enumerate(range(1, n + 1)):
        for row in range(k):
            H[row, col] = (val >> (k - 1 - row)) & 1
    return H

_H = _build_H(_HAMMING_K)


def _syndrome(bits: NDArray[np.int32]) -> NDArray[np.int32]:
    """Compute syndrome s = H @ x mod 2 for a codeword of _CODEWORD_LEN bits."""
    return (_H @ bits) % 2


def _embed_codeword(
    lsbs: NDArray[np.int32],
    payload_bits: NDArray[np.int32],
) -> NDArray[np.int32]:
    """
    Embed k payload bits into a codeword of n = 2^k - 1 pixel LSBs.
    Returns modified LSBs (at most 1 changed).
    """
    s = _syndrome(lsbs)                   # current syndrome
    t = payload_bits                       # target syndrome

    diff = (s ^ t)                         # k-bit XOR

    if np.all(diff == 0):
        return lsbs.copy()                 # already correct — no change

    # Find column j where H[:, j] == diff
    for j in range(_CODEWORD_LEN):
        if np.array_equal(_H[:, j], diff):
            modified = lsbs.copy()
            modified[j] ^= 1              # flip exactly one bit
            return modified

    # Should never reach here for valid Hamming code
    return lsbs.copy()


def _extract_codeword(lsbs: NDArray[np.int32]) -> NDArray[np.int32]:
    """Extract k bits from a codeword of n LSBs via syndrome."""
    return _syndrome(lsbs)


@register_method
class MatrixF5Method(BaseMethod):
    """
    F5/Matrix encoding — Hamming-code-based steganography.

    Achieves 3 bits per change (vs 1 bit for LSB), significantly reducing
    the number of pixel modifications and improving security.  Uses the
    (7, 4, 3) Hamming code: 3 bits embedded into 7 pixels, at most 1 changed.
    """

    method_id    = EmbedMethod.MATRIX_F5
    display_name = "Matrix F5 (Hamming Encoding)"
    description  = (
        "Embeds 3 bits per 7-pixel codeword (Hamming matrix encoding). "
        "At most 1 pixel LSB changed per codeword — 3× fewer changes than "
        "plain LSB. Password shuffles pixel order for security. "
        "Implements F5-class matrix steganography (Westfeld 2001)."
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
        channels = min(image.shape[2] if image.ndim == 3 else 1, 3)
        total_pixels = h * w * channels
        n_codewords = total_pixels // _CODEWORD_LEN

        frac      = _CAPACITY_FRACTIONS[security_level]
        safe_cw   = int(n_codewords * frac)
        max_cw    = int(n_codewords * _CAPACITY_FRACTIONS[SecurityLevel.LOW])
        safe_bits = safe_cw * _HAMMING_K
        max_bits  = max_cw * _HAMMING_K

        # PSNR estimate: fewer changes → higher PSNR than plain LSB
        psnr_est = {
            SecurityLevel.LOW:    45.0,
            SecurityLevel.MEDIUM: 52.0,
            SecurityLevel.HIGH:   60.0,
        }[security_level]

        return CapacityReport(
            method=self.method_id,
            max_bits=max_bits,
            safe_bits=safe_bits,
            security_level=security_level,
            psnr_estimate_db=psnr_est,
            ssim_estimate=0.998,
            notes=[
                f"Hamming (7,4,3): 3 bits per 7-pixel codeword, ≤1 change/codeword.",
                f"Total codewords available: {n_codewords}.",
                "Embedding efficiency: 3 bits/change vs 1 bit/change for LSB.",
            ],
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _get_pixel_permutation(
        self,
        total_pixels: int,
        password: str,
    ) -> NDArray[np.int64]:
        """Password-seeded pixel permutation for security."""
        seed = int(
            hashlib.sha256(
                f"matrix_f5:{password}:{total_pixels}".encode()
            ).hexdigest(), 16
        ) % 2**32
        rng = np.random.default_rng(seed)
        return rng.permutation(total_pixels)

    # ------------------------------------------------------------------
    # embed
    # ------------------------------------------------------------------

    def embed(
        self,
        image: NDArray[np.uint8],
        payload_bits: list[int],
        config: EmbedConfig,
    ) -> NDArray[np.uint8]:
        stego     = image.copy()
        h, w      = stego.shape[:2]
        channels  = min(stego.shape[2] if stego.ndim == 3 else 1, 3)
        flat_size = h * w * channels

        cap = self.capacity(image, config.security_level)
        self._validate_capacity(payload_bits, cap)

        # Flatten image to pixel-channel stream
        if stego.ndim == 3:
            flat = stego[:, :, :channels].reshape(-1)
        else:
            flat = stego.reshape(-1)

        perm = self._get_pixel_permutation(flat_size, config.password)

        # Embed codeword by codeword
        bit_idx = 0
        cw_start = 0
        n_payload = len(payload_bits)

        while bit_idx + _HAMMING_K <= n_payload and cw_start + _CODEWORD_LEN <= flat_size:
            # Gather codeword indices from permutation
            indices = perm[cw_start: cw_start + _CODEWORD_LEN]
            lsbs    = np.array([int(flat[i]) & 1 for i in indices], dtype=np.int32)

            # k-bit payload chunk
            msg_bits = np.array(
                payload_bits[bit_idx: bit_idx + _HAMMING_K], dtype=np.int32
            )

            new_lsbs = _embed_codeword(lsbs, msg_bits)

            # Write modified LSBs back
            for j, idx in enumerate(indices):
                orig = int(flat[idx])
                flat[idx] = np.uint8((orig & ~1) | int(new_lsbs[j]))

            bit_idx  += _HAMMING_K
            cw_start += _CODEWORD_LEN

        # Write flat back into stego
        if stego.ndim == 3:
            stego[:, :, :channels] = flat.reshape(h, w, channels)
        else:
            stego = flat.reshape(h, w)

        return stego

    # ------------------------------------------------------------------
    # extract
    # ------------------------------------------------------------------

    def extract(
        self,
        image: NDArray[np.uint8],
        config: EmbedConfig,
    ) -> list[int]:
        h, w      = image.shape[:2]
        channels  = min(image.shape[2] if image.ndim == 3 else 1, 3)
        flat_size = h * w * channels

        if image.ndim == 3:
            flat = image[:, :, :channels].reshape(-1)
        else:
            flat = image.reshape(-1)

        cap  = self.capacity(image, config.security_level)
        perm = self._get_pixel_permutation(flat_size, config.password)

        bits: list[int] = []
        cw_start  = 0
        max_bits  = cap.safe_bits

        while len(bits) + _HAMMING_K <= max_bits and cw_start + _CODEWORD_LEN <= flat_size:
            indices = perm[cw_start: cw_start + _CODEWORD_LEN]
            lsbs    = np.array([int(flat[i]) & 1 for i in indices], dtype=np.int32)
            extracted = _extract_codeword(lsbs)
            bits.extend(extracted.tolist())
            cw_start += _CODEWORD_LEN

        return bits
