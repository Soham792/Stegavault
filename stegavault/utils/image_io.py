"""
stegavault.utils.image_io
--------------------------
Image loading, saving, format detection, and metric computation.
All image operations go through this module so the rest of StegaVault
stays decoupled from Pillow internals.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from stegavault.core.exceptions import UnsupportedFormatError
from stegavault.core.models import CarrierType

# Supported image formats
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
)


def load_image(path: Path | str) -> tuple[NDArray[np.uint8], str]:
    """
    Load an image and return (array, mode).

    Returns
    -------
    array : uint8 ndarray of shape (H, W) or (H, W, C)
    mode  : PIL mode string, e.g. 'RGB', 'RGBA', 'L'

    Raises
    ------
    UnsupportedFormatError  if the file extension is not supported.
    FileNotFoundError       if the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise UnsupportedFormatError(
            f"Unsupported image format: {path.suffix!r}. "
            f"Supported: {sorted(IMAGE_EXTENSIONS)}"
        )
    img = Image.open(path)
    # Normalise to RGB so all downstream methods see exactly 3 channels.
    # RGBA screenshots, palette-mode (P), grayscale (L), etc. are all converted.
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.array(img, dtype=np.uint8), img.mode


def save_image(array: NDArray[np.uint8], path: Path | str, mode: str = "RGB") -> None:
    """
    Save a uint8 ndarray as an image file.

    PNG is always lossless.  JPEG quality defaults to 95 to preserve LSBs;
    call :func:`save_jpeg_quality` for social-media simulation.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(array, mode=mode)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        img.save(path, format="JPEG", quality=95, subsampling=0)
    else:
        img.save(path)


def save_jpeg_quality(
    array: NDArray[np.uint8],
    path: Path | str,
    quality: int = 85,
    mode: str = "RGB",
) -> bytes:
    """
    Save as JPEG at the given quality and return raw bytes.
    Used by the JPEG-survival test in the robust embedding methods.
    """
    import io
    path = Path(path)
    img = Image.fromarray(array, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, subsampling=0)
    raw = buf.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return raw


def image_to_bytes(array: NDArray[np.uint8], fmt: str = "PNG", mode: str = "RGB") -> bytes:
    """Encode ndarray to bytes in the given format without writing to disk."""
    import io
    img = Image.fromarray(array, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def bytes_to_image(data: bytes) -> tuple[NDArray[np.uint8], str]:
    """Decode raw image bytes to (array, mode), always normalised to RGB."""
    import io
    img = Image.open(io.BytesIO(data))
    if img.mode != "RGB":
        img = img.convert("RGB")
    return np.array(img, dtype=np.uint8), img.mode


def detect_carrier_type(path: Path | str) -> CarrierType:
    """Infer CarrierType from file extension."""
    suffix = Path(path).suffix.lower()
    mapping = {
        ".png":  CarrierType.IMAGE_PNG,
        ".jpg":  CarrierType.IMAGE_JPEG,
        ".jpeg": CarrierType.IMAGE_JPEG,
        ".bmp":  CarrierType.IMAGE_BMP,
        ".tiff": CarrierType.IMAGE_TIFF,
        ".tif":  CarrierType.IMAGE_TIFF,
        ".wav":  CarrierType.AUDIO_WAV,
        ".flac": CarrierType.AUDIO_FLAC,
        ".mp4":  CarrierType.VIDEO_MP4,
        ".pdf":  CarrierType.PDF,
        ".html": CarrierType.HTML,
        ".txt":  CarrierType.TEXT,
    }
    if suffix not in mapping:
        raise UnsupportedFormatError(f"Cannot detect carrier type for extension {suffix!r}.")
    return mapping[suffix]


# ---------------------------------------------------------------------------
# Image quality metrics
# ---------------------------------------------------------------------------

def compute_psnr(original: NDArray[np.uint8], stego: NDArray[np.uint8]) -> float:
    """
    Peak Signal-to-Noise Ratio (dB).
    Higher is better; values above 40 dB are considered imperceptible.
    Returns inf if the images are identical.
    """
    mse = np.mean((original.astype(np.float64) - stego.astype(np.float64)) ** 2)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def compute_ssim(original: NDArray[np.uint8], stego: NDArray[np.uint8]) -> float:
    """
    Structural Similarity Index (SSIM).
    Returns a value in [0, 1]; values above 0.99 are considered imperceptible.

    Implements the Wang et al. (2004) formula with k1=0.01, k2=0.03, L=255.
    Operates on grayscale; if input is RGB, converts first.
    """
    if original.ndim == 3:
        # Luminance-weighted grayscale (ITU-R BT.601)
        # Slice to first 3 channels in case an RGBA array slips through.
        weights = np.array([0.299, 0.587, 0.114])
        orig_g = (original[:, :, :3].astype(np.float64) @ weights)
        steg_g = (stego[:, :, :3].astype(np.float64)    @ weights)
    else:
        orig_g = original.astype(np.float64)
        steg_g = stego.astype(np.float64)

    L  = 255.0
    k1, k2 = 0.01, 0.03
    c1, c2 = (k1 * L) ** 2, (k2 * L) ** 2

    mu1    = np.mean(orig_g)
    mu2    = np.mean(steg_g)
    sigma1 = np.var(orig_g)
    sigma2 = np.var(steg_g)
    sigma12 = np.mean((orig_g - mu1) * (steg_g - mu2))

    numerator   = (2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)
    denominator = (mu1 ** 2 + mu2 ** 2 + c1) * (sigma1 + sigma2 + c2)
    return float(numerator / denominator)


def compute_ber(original_bits: list[int], recovered_bits: list[int]) -> float:
    """
    Bit Error Rate: fraction of bits that differ.
    0.0 = perfect recovery; 0.5 = random noise (no signal).
    """
    if not original_bits or len(original_bits) != len(recovered_bits):
        raise ValueError("Bit lists must be non-empty and equal length.")
    errors = sum(a != b for a, b in zip(original_bits, recovered_bits))
    return errors / len(original_bits)
