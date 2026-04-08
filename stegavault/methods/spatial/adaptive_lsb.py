"""
stegavault.methods.spatial.adaptive_lsb
----------------------------------------
Adaptive Multi-Bit LSB Steganography with Texture-Complexity Routing.

Algorithm overview
------------------
1. Divide the image into non-overlapping 8×8 blocks.
2. For each block, compute a local complexity score using the variance of
   a Fast Discrete Haar Wavelet Transform (detail coefficients).
3. Map the complexity score to an embedding depth d ∈ {1, 2, 3, 4} bits:
     - Smooth regions (sky, uniform backgrounds):  d = 1 bit   (MEDIUM)
     - Mid-complexity (gradients, soft textures):  d = 2 bits
     - High-complexity (edges, fine textures):     d = 3–4 bits
4. Replace the lowest d bits of each pixel with payload bits.
5. Extraction mirrors steps 1–4 exactly; no side-channel needed because the
   complexity routing is deterministic from the stego image itself.

Security properties
-------------------
* Adaptive depth minimises the global PSNR loss vs fixed-depth LSB.
* High-complexity regions mask more distortion — closer to the HILL cost
  function ideal (see hill_cost.py) without STC overhead.
* Susceptible to WS (Weighted Stego) and SRM steganalysis at HIGH depth;
  prefer HILL_COST for security-critical use.

References
----------
* PLOS ONE 2024 systematic review (125 papers) — capacity/imperceptibility
  tradeoff analysis.
* Haar wavelet texture complexity: Lam & Bhanu, IEEE TIP 1996.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

import pywt  # PyWavelets

from stegavault.core.base_method import BaseMethod
from stegavault.core.models import (
    CapacityReport,
    EmbedConfig,
    EmbedMethod,
    SecurityLevel,
)
from stegavault.methods.registry import register_method

# Depth table: SecurityLevel → max bits per pixel channel
_DEPTH_CAP: dict[SecurityLevel, int] = {
    SecurityLevel.LOW:    4,
    SecurityLevel.MEDIUM: 3,
    SecurityLevel.HIGH:   2,
}

# Complexity thresholds — empirically tuned on BOSS Base v1.01
_COMPLEXITY_THRESHOLDS = (100.0, 500.0, 1500.0)  # variance of detail coeffs


def _block_complexity(block: NDArray[np.float64]) -> float:
    """
    Compute texture complexity of an 8×8 block via Haar DWT detail variance.
    Returns a non-negative float; higher = more texture.
    """
    _, (cH, cV, cD) = pywt.dwt2(block, "haar")
    detail = np.concatenate([cH.ravel(), cV.ravel(), cD.ravel()])
    return float(np.var(detail))


def _depth_for_complexity(complexity: float, max_depth: int) -> int:
    """Map complexity score to embedding depth, clipped to *max_depth*."""
    if complexity < _COMPLEXITY_THRESHOLDS[0]:
        depth = 1
    elif complexity < _COMPLEXITY_THRESHOLDS[1]:
        depth = 2
    elif complexity < _COMPLEXITY_THRESHOLDS[2]:
        depth = 3
    else:
        depth = 4
    return min(depth, max_depth)


def _build_depth_map(
    image: NDArray[np.uint8],
    security_level: SecurityLevel,
) -> NDArray[np.int32]:
    """
    Return an (H, W) integer array where each value is the embedding depth
    (number of LSBs to use) for that pixel.

    To ensure extraction matches embedding, complexity is computed on a
    version of the image with LSBs zeroed out (MSBs are stable).
    """
    h, w = image.shape[:2]
    # Zero out lower 4 bits to ensure complexity is stable under embedding
    stable_image = image & 0xF0
    gray = stable_image[:, :, :3] @ np.array([0.299, 0.587, 0.114])
    max_depth = _DEPTH_CAP[security_level]
    depth_map = np.ones((h, w), dtype=np.int32)

    for row in range(0, h - 7, 8):
        for col in range(0, w - 7, 8):
            block = gray[row : row + 8, col : col + 8].astype(np.float64)
            if block.shape != (8, 8):
                continue
            complexity = _block_complexity(block)
            depth = _depth_for_complexity(complexity, max_depth)
            depth_map[row : row + 8, col : col + 8] = depth

    return depth_map


@register_method
class AdaptiveLSBMethod(BaseMethod):
    """Adaptive Multi-Bit LSB with Haar-wavelet texture-complexity routing."""

    method_id    = EmbedMethod.ADAPTIVE_LSB
    display_name = "Adaptive Multi-Bit LSB"
    description  = (
        "Embeds 1–4 bits per pixel channel based on local texture complexity. "
        "Smooth regions use 1 bit; high-frequency areas use up to 4 bits. "
        "Maximises capacity while minimising perceptual distortion."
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
        h, w, c = image.shape if image.ndim == 3 else (*image.shape, 1)
        channels = min(c, 3)  # R, G, B only — skip alpha

        depth_map = _build_depth_map(image, security_level)
        total_bits = int(np.sum(depth_map)) * channels

        # Rough PSNR estimate: mean depth d → MSE ≈ (2^d - 1)^2 / 3
        mean_depth = float(np.mean(depth_map))
        mse_est = ((2 ** mean_depth - 1) ** 2) / 3.0
        psnr_est = 10.0 * np.log10(255.0 ** 2 / mse_est) if mse_est > 0 else float("inf")

        # SSIM estimate — empirical linear approximation
        ssim_est = max(0.95, 1.0 - mean_depth * 0.006)

        notes: list[str] = []
        if security_level == SecurityLevel.HIGH:
            notes.append(
                "HIGH security limits depth to 2 bits; use HILL_COST for better "
                "resistance to SRM steganalysis."
            )

        return CapacityReport(
            method=self.method_id,
            max_bits=int(np.sum(_build_depth_map(image, SecurityLevel.LOW))) * channels,
            safe_bits=total_bits,
            security_level=security_level,
            psnr_estimate_db=round(psnr_est, 2),
            ssim_estimate=round(ssim_est, 4),
            notes=notes,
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
        stego = image.copy()
        h, w = stego.shape[:2]
        channels = min(stego.shape[2] if stego.ndim == 3 else 1, 3)

        depth_map = _build_depth_map(image, config.security_level)
        cap_report = self.capacity(image, config.security_level)
        self._validate_capacity(payload_bits, cap_report)

        try:
            from stegavault_rust import adaptive_lsb_embed
            stego_flat = stego.ravel().astype(np.uint8)
            bits_arr   = np.array(payload_bits, dtype=np.uint8)
            depth_flat = depth_map.ravel().astype(np.uint8)
            stego_vec, _ = adaptive_lsb_embed(
                stego_flat, bits_arr, depth_flat, h, w, channels
            )
            return np.asarray(stego_vec, dtype=np.uint8).reshape(stego.shape)
        except ImportError:
            pass

        bit_idx = 0
        total_bits = len(payload_bits)

        for row in range(h):
            if bit_idx >= total_bits:
                break
            for col in range(w):
                if bit_idx >= total_bits:
                    break
                depth = depth_map[row, col]
                mask = (1 << depth) - 1           # e.g. depth=3 → 0b111
                for ch in range(channels):
                    if bit_idx >= total_bits:
                        break
                    # Pack up to *depth* bits into this pixel channel
                    chunk_bits = payload_bits[bit_idx : bit_idx + depth]
                    # Pad if we're at the end
                    chunk_bits += [0] * (depth - len(chunk_bits))
                    chunk_val = 0
                    for b in chunk_bits:
                        chunk_val = (chunk_val << 1) | b
                    stego[row, col, ch] = (int(stego[row, col, ch]) & ~mask) | chunk_val
                    bit_idx += depth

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
        channels = min(image.shape[2] if image.ndim == 3 else 1, 3)
        depth_map = _build_depth_map(image, config.security_level)

        bits: list[int] = []
        for row in range(h):
            for col in range(w):
                depth = depth_map[row, col]
                for ch in range(channels):
                    pixel_val = int(image[row, col, ch])
                    for shift in range(depth - 1, -1, -1):
                        bits.append((pixel_val >> shift) & 1)

        return bits
