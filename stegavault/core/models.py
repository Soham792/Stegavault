"""
stegavault.core.models
----------------------
Shared dataclasses and enums used across all layers of StegaVault.
Keep this module import-light — it must load with zero heavy dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class SecurityLevel(Enum):
    """
    Controls the payload/imperceptibility tradeoff.

    LOW   → maximum capacity, visible to advanced steganalysis
    MEDIUM → balanced (default)
    HIGH  → minimum detectability, reduced capacity
    """
    LOW = auto()
    MEDIUM = auto()
    HIGH = auto()


class CarrierType(Enum):
    """Supported carrier media types."""
    IMAGE_PNG  = "png"
    IMAGE_JPEG = "jpeg"
    IMAGE_BMP  = "bmp"
    IMAGE_TIFF = "tiff"
    AUDIO_WAV  = "wav"
    AUDIO_FLAC = "flac"
    VIDEO_MP4  = "mp4"
    PDF        = "pdf"
    HTML       = "html"
    TEXT       = "txt"


class EmbedMethod(str, Enum):
    """All supported embedding methods.  String values match CLI flags."""
    # Spatial
    ADAPTIVE_LSB  = "adaptive_lsb"
    PVD_PLUS      = "pvd_plus"
    HILL_COST     = "hill_cost"
    MATRIX_F5     = "matrix_f5"
    # Frequency
    DCT_JSTEG     = "dct_jsteg"
    DWT_SUBBAND   = "dwt_subband"
    SPREAD_SPEC   = "spread_spectrum"
    # Compression-survival
    JPEG_ROBUST   = "jpeg_robust"
    # Audio
    LSB_AUDIO     = "lsb_audio"
    PHASE_CODING  = "phase_coding"
    ECHO_HIDING   = "echo_hiding"
    # Document
    PDF_META      = "pdf_meta"
    HTML_SEMANTIC = "html_semantic"
    LINGUISTIC    = "linguistic"
    # Video
    VIDEO_LSB     = "video_lsb"
    MOTION_VECTOR = "motion_vector"
    H264_NAL      = "h264_nal"
    # Network
    TCP_ISN       = "tcp_isn"
    # Advanced (Phase 8)
    HILL_STC      = "hill_stc"


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CapacityReport:
    """
    Output of a capacity-estimation pass.

    Attributes
    ----------
    method:             EmbedMethod used for estimation
    max_bits:           Total embeddable bits at LOW security
    safe_bits:          Embeddable bits at the requested SecurityLevel
    safe_bytes:         safe_bits // 8  (convenience)
    psnr_estimate_db:   Estimated PSNR after embedding safe_bits (dB)
    ssim_estimate:      Estimated SSIM (0–1, higher is better)
    security_level:     The SecurityLevel used for this report
    notes:              Human-readable warnings or caveats
    """
    method: EmbedMethod
    max_bits: int
    safe_bits: int
    security_level: SecurityLevel
    psnr_estimate_db: float = 0.0
    ssim_estimate: float = 1.0
    notes: list[str] = field(default_factory=list)

    @property
    def safe_bytes(self) -> int:
        return self.safe_bits // 8


@dataclass
class EmbedResult:
    """
    Returned after a successful embed operation.

    Attributes
    ----------
    stego_path:      Path to the written stego file (None if in-memory)
    stego_bytes:     Raw stego file bytes
    method:          Method used
    payload_bits:    Number of payload bits embedded (including overhead)
    psnr_db:         Actual PSNR vs original
    ssim:            Actual SSIM vs original
    capacity_report: Full CapacityReport from the pre-flight check
    metadata:        Method-specific metadata (e.g. quantization matrix used)
    """
    stego_bytes: bytes
    method: EmbedMethod
    payload_bits: int
    psnr_db: float
    ssim: float
    capacity_report: CapacityReport
    stego_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractResult:
    """Returned after a successful extract operation."""
    payload: bytes
    method: EmbedMethod
    bits_recovered: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalysisReport:
    """
    Output of a steganalysis pass on a suspected stego file.

    Attributes
    ----------
    file_path:          Path of the analysed file
    verdict:            "CLEAN" | "SUSPICIOUS" | "STEGO_DETECTED"
    confidence:         0.0–1.0 probability of stego content
    methods_triggered:  List of detectors that fired
    metrics:            Dict of computed metrics (chi2, rs_ratio, etc.)
    ai_explanation:     Natural-language explanation from AI backend
    grad_cam_path:      Path to Grad-CAM heatmap image (if generated)
    """
    file_path: Path
    verdict: str
    confidence: float
    methods_triggered: list[str]
    metrics: dict[str, float]
    ai_explanation: str = ""
    grad_cam_path: Path | None = None


@dataclass
class EmbedConfig:
    """
    Full configuration object for an embed operation.
    Passed from CLI / TUI / Web down to StegaCore.
    """
    carrier_path: Path
    payload: bytes
    method: EmbedMethod
    password: str
    output_path: Path | None = None
    security_level: SecurityLevel = SecurityLevel.MEDIUM
    compression_quality: int = 85          # JPEG target quality (social-media mode)
    enable_ecc: bool = True                # Error-correcting codes
    ecc_redundancy: float = 0.4            # Fraction of bits as ECC overhead
    deniable_password: str | None = None   # Duress password for deniable crypto
    nested_layers: list["EmbedConfig"] = field(default_factory=list)  # Matryoshka
    custom_params: dict[str, Any] = field(default_factory=dict)
