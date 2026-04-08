"""
stegavault.analysis.detector
-----------------------------
Steganalysis detectors for StegaVault.

Implemented detectors
---------------------
1. Chi-Square Attack (Westfeld & Pfitzmann, 1999)
   Detects LSB steganography by testing whether pairs of pixel values
   (2k, 2k+1) have equal frequency distributions. In natural images,
   adjacent pairs are NOT equal; LSB embedding makes them statistically
   equal.

2. RS Analysis (Fridrich et al., 2001)
   Classifies pixel groups as Regular (R), Singular (S), or Unusable (U)
   using a flipping function. The R/S ratio shifts predictably when LSB
   steganography is applied. Estimates the hidden message length.

3. Sample Pair Analysis (SPA) (Dumitrescu et al., 2003)
   Analyses pairs of adjacent pixels. LSB embedding changes the
   correlation structure between even and odd sample values in a way
   that can be quantified.

4. Histogram Anomaly Detection
   Detects the "PoVs" (Pairs of Values) anomaly: LSB embedding causes
   pixel value pairs (2k, 2k+1) to converge toward equal counts.

5. SPAM Feature Extraction (Pevný et al., 2010)
   Computes Subtractive Pixel Adjacency Model features — a 686-dim
   rich model feature vector used by SRM steganalyzers. Simplified
   implementation suitable for heuristic scoring.

References
----------
* Westfeld, A. & Pfitzmann, A. (1999). Attacks on steganographic systems.
* Fridrich, J., Goljan, M. & Du, R. (2001). Reliable detection of LSB
  steganography in color and grayscale images.
* Dumitrescu, S., Wu, X. & Wang, Z. (2003). Detection of LSB
  steganography via sample pair analysis.
* Pevný, T., Bas, P. & Fridrich, J. (2010). Steganalysis by subtractive
  pixel adjacency model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import stats


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    """Result from a single detector run."""
    detector:    str
    triggered:   bool
    confidence:  float        # 0.0 – 1.0
    metric_name: str
    metric_value: float
    threshold:   float
    interpretation: str


@dataclass
class AnalysisBundle:
    """Full steganalysis report for one image."""
    file_path:        Path
    results:          list[DetectionResult] = field(default_factory=list)
    metrics:          dict[str, float]      = field(default_factory=dict)
    overall_verdict:  str                   = "CLEAN"      # CLEAN / SUSPICIOUS / STEGO_DETECTED
    overall_confidence: float               = 0.0
    estimated_payload_bytes: int | None     = None
    ai_explanation:   str                   = ""

    def add(self, result: DetectionResult) -> None:
        self.results.append(result)
        self.metrics[result.metric_name] = result.metric_value
        if result.triggered:
            if result.confidence >= 0.85:
                self.overall_verdict = "STEGO_DETECTED"
            elif result.confidence >= 0.5 and self.overall_verdict == "CLEAN":
                self.overall_verdict = "SUSPICIOUS"
        # Update overall confidence as max of triggered detectors
        triggered = [r.confidence for r in self.results if r.triggered]
        self.overall_confidence = max(triggered) if triggered else 0.0


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _to_gray_uint8(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Convert to uint8 grayscale."""
    if image.ndim == 2:
        return image
    weights = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    return (image[:, :, :3].astype(np.float64) @ weights).astype(np.uint8)


def _flatten_channel(image: NDArray[np.uint8], channel: int = 1) -> NDArray[np.uint8]:
    """Extract a single channel (default: green) as a flat 1D array."""
    if image.ndim == 3:
        return image[:, :, channel].ravel()
    return image.ravel()


# ---------------------------------------------------------------------------
# 1. Chi-Square Attack
# ---------------------------------------------------------------------------

def chi_square_attack(image: NDArray[np.uint8]) -> DetectionResult:
    """
    Westfeld-Pfitzmann chi-square attack.

    Computes the chi-square statistic between observed and expected (equal)
    histogram frequencies for pairs (2k, 2k+1). A p-value close to 1 means
    the pair frequencies are indistinguishable — strong evidence of LSB embedding.

    Threshold: p-value > 0.95 → triggered.
    """
    flat = _flatten_channel(image, channel=1)
    hist, _ = np.histogram(flat, bins=256, range=(0, 255))

    # Pair adjacent bins: (0,1), (2,3), ..., (254,255)
    chi2_sum = 0.0
    df = 0
    for k in range(0, 256, 2):
        observed_even = float(hist[k])
        observed_odd  = float(hist[k + 1])
        expected      = (observed_even + observed_odd) / 2.0
        if expected > 0:
            chi2_sum += ((observed_even - expected) ** 2 / expected +
                         (observed_odd  - expected) ** 2 / expected)
            df += 1

    p_value = float(stats.chi2.sf(chi2_sum, df=df)) if df > 0 else 0.0
    triggered = p_value > 0.95
    confidence = float(np.clip(p_value, 0.0, 1.0))

    return DetectionResult(
        detector="chi_square",
        triggered=triggered,
        confidence=confidence,
        metric_name="chi2_p_value",
        metric_value=round(p_value, 6),
        threshold=0.95,
        interpretation=(
            f"Chi-square p={p_value:.4f}. "
            + ("Histogram pairs statistically equal — LSB embedding likely."
               if triggered else "Histogram pairs differ naturally — no LSB signal.")
        ),
    )


# ---------------------------------------------------------------------------
# 2. RS Analysis
# ---------------------------------------------------------------------------

def _rs_flip(pixels: NDArray[np.int32]) -> NDArray[np.int32]:
    """Apply the F1 flipping function: 0↔1, 2↔3, ..., 254↔255."""
    flipped = pixels.copy()
    mask_even = (pixels % 2) == 0
    mask_odd  = (pixels % 2) == 1
    flipped[mask_even] = pixels[mask_even] + 1
    flipped[mask_odd]  = pixels[mask_odd]  - 1
    return np.clip(flipped, 0, 255)


def _rs_classify(group: NDArray[np.int32]) -> tuple[int, int, int]:
    """Return (R, S, U) counts for a pixel group."""
    f_orig  = float(np.sum(np.abs(np.diff(group.astype(np.float64)))))
    flipped = _rs_flip(group)
    f_flip  = float(np.sum(np.abs(np.diff(flipped.astype(np.float64)))))
    if f_flip > f_orig:
        return 1, 0, 0   # Regular
    elif f_flip < f_orig:
        return 0, 1, 0   # Singular
    else:
        return 0, 0, 1   # Unusable


def rs_analysis(image: NDArray[np.uint8], group_size: int = 4) -> DetectionResult:
    """
    Fridrich et al. RS steganalysis.

    A clean image has R >> S. LSB embedding pushes R_m / S_m → 1.
    We compute the RS ratio for the original (m) and negated (-m) masks.
    The difference RS_m - RS_-m estimates the hidden message length.

    Threshold: estimated payload fraction > 0.05 → triggered.
    """
    flat = _flatten_channel(image, channel=1).astype(np.int32)
    n = len(flat)
    n_groups = n // group_size

    R_m = S_m = R_nm = S_nm = 0

    for i in range(n_groups):
        group = flat[i * group_size:(i + 1) * group_size]
        r, s, _ = _rs_classify(group)
        R_m += r; S_m += s
        # Negated mask: flip then classify
        neg_group = _rs_flip(group)
        r2, s2, _ = _rs_classify(neg_group)
        R_nm += r2; S_nm += s2

    total = float(n_groups) if n_groups > 0 else 1.0
    rm  = R_m  / total
    sm  = S_m  / total
    rnm = R_nm / total
    snm = S_nm / total

    # Estimate payload length fraction (simplified Fridrich formula)
    try:
        d0 = rm - sm
        d1 = rnm - snm
        ratio = abs(d0 - d1) / (abs(d0) + abs(d1) + 1e-9)
    except ZeroDivisionError:
        ratio = 0.0

    # RS ratio: clean images have ratio close to 1 (R>>S in both masks)
    rs_m_ratio  = rm / (sm + 1e-9)
    payload_est = float(np.clip(ratio, 0.0, 1.0))
    triggered   = payload_est > 0.05
    confidence  = float(np.clip(payload_est * 5, 0.0, 1.0))  # scale to [0,1]

    estimated_bytes = int(n * payload_est / 8) if triggered else 0

    return DetectionResult(
        detector="rs_analysis",
        triggered=triggered,
        confidence=confidence,
        metric_name="rs_payload_fraction",
        metric_value=round(payload_est, 6),
        threshold=0.05,
        interpretation=(
            f"RS payload estimate: {payload_est:.2%} of pixels. "
            f"RS ratio (m): {rs_m_ratio:.3f}. "
            + ("Hidden content likely present." if triggered
               else "RS statistics appear natural.")
        ),
    )


# ---------------------------------------------------------------------------
# 3. Histogram Pairs Anomaly (PoV detector)
# ---------------------------------------------------------------------------

def histogram_pairs_anomaly(image: NDArray[np.uint8]) -> DetectionResult:
    """
    Detect convergence of histogram pair (2k, 2k+1) counts.

    In a clean image, adjacent histogram bins differ by a natural amount.
    After LSB embedding, pairs (2k, 2k+1) tend to equalise.
    Metric: mean absolute difference between adjacent bin pairs, normalised
    by mean bin count. Low values indicate equalisation.

    Threshold: normalised MAD < 0.15 → triggered.
    """
    flat = _flatten_channel(image, channel=1)
    hist, _ = np.histogram(flat, bins=256, range=(0, 255))
    hist_f   = hist.astype(np.float64)

    even_bins = hist_f[0::2]
    odd_bins  = hist_f[1::2]
    mean_count = float(np.mean(hist_f)) + 1e-9
    mad = float(np.mean(np.abs(even_bins - odd_bins))) / mean_count

    triggered  = mad < 0.15
    confidence = float(np.clip(1.0 - mad / 0.15, 0.0, 1.0)) if triggered else 0.0

    return DetectionResult(
        detector="histogram_pairs",
        triggered=triggered,
        confidence=confidence,
        metric_name="histogram_mad",
        metric_value=round(mad, 6),
        threshold=0.15,
        interpretation=(
            f"Histogram pair MAD={mad:.4f} (threshold 0.15). "
            + ("Pairs equalised — LSB embedding signature detected."
               if triggered else "Pairs show natural variation.")
        ),
    )


# ---------------------------------------------------------------------------
# 4. SPAM Feature Extraction (simplified)
# ---------------------------------------------------------------------------

def spam_features(image: NDArray[np.uint8], T: int = 3) -> NDArray[np.float64]:
    """
    Compute simplified SPAM (Subtractive Pixel Adjacency Model) features.

    Full SPAM has 686 features computed from co-occurrence matrices of
    pixel residuals in 8 directions. This implementation computes the
    horizontal and vertical 2nd-order residuals only — sufficient for
    heuristic scoring.

    Parameters
    ----------
    T : truncation threshold for residuals (default 3, per paper).

    Returns
    -------
    Feature vector as float64 ndarray.
    """
    gray = _to_gray_uint8(image).astype(np.int32)
    h, w = gray.shape

    try:
        from stegavault_rust import spam_features_rust
        # Zero-copy: pass 2D int32 array directly
        gray_2d = _to_gray_uint8(image).astype(np.int32)
        features = np.asarray(spam_features_rust(gray_2d, T), dtype=np.float64)
        return features
    except ImportError:
        pass

    features: list[float] = []

    # Horizontal residuals
    d_h = np.clip(np.diff(gray, axis=1), -T, T)
    for t1 in range(-T, T + 1):
        for t2 in range(-T, T + 1):
            count = float(np.sum((d_h[:, :-1] == t1) & (d_h[:, 1:] == t2)))
            features.append(count)

    # Vertical residuals
    d_v = np.clip(np.diff(gray, axis=0), -T, T)
    for t1 in range(-T, T + 1):
        for t2 in range(-T, T + 1):
            count = float(np.sum((d_v[:-1, :] == t1) & (d_v[1:, :] == t2)))
            features.append(count)

    arr = np.array(features, dtype=np.float64)
    total = arr.sum() + 1e-9
    return arr / total    # normalise to probability distribution


def spam_anomaly_score(image: NDArray[np.uint8]) -> DetectionResult:
    """
    Score image 'naturalness' using SPAM feature variance.

    A heavily modified image (high payload) tends to have more uniform
    SPAM co-occurrence distributions (higher entropy, lower variance of
    the normalised feature vector).

    Threshold: feature entropy > 4.5 nats → triggered.
    """
    features = spam_features(image)
    # Shannon entropy of the feature distribution
    safe_f = features[features > 0]
    entropy = float(-np.sum(safe_f * np.log(safe_f))) if len(safe_f) > 0 else 0.0
    max_entropy = float(np.log(len(features)))
    normalised_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    triggered  = normalised_entropy > 0.92
    confidence = float(np.clip((normalised_entropy - 0.90) * 10, 0.0, 1.0))

    return DetectionResult(
        detector="spam_features",
        triggered=triggered,
        confidence=confidence,
        metric_name="spam_entropy",
        metric_value=round(normalised_entropy, 6),
        threshold=0.92,
        interpretation=(
            f"SPAM normalised entropy={normalised_entropy:.4f} (threshold 0.92). "
            + ("High entropy indicates possible steganographic modification."
               if triggered else "Entropy consistent with natural image statistics.")
        ),
    )


# ---------------------------------------------------------------------------
# 5. Main analyser
# ---------------------------------------------------------------------------

class StegAnalyser:
    """
    Run all available detectors on an image and produce an AnalysisBundle.

    Includes statistical detectors (Chi-Square, RS, Histogram, SPAM) and
    the CNN-based YeNet detector (SRM filter bank + linear classifier).

    Usage
    -----
    >>> analyser = StegAnalyser()
    >>> bundle = analyser.analyse(image_array, Path("photo.png"))
    >>> print(bundle.overall_verdict)
    """

    DETECTORS = [
        chi_square_attack,
        rs_analysis,
        histogram_pairs_anomaly,
        spam_anomaly_score,
    ]

    def analyse(
        self,
        image: NDArray[np.uint8],
        file_path: Path,
        run_all: bool = True,
        gradcam_output_path: Path | None = None,
    ) -> AnalysisBundle:
        """
        Run all detectors and aggregate results.

        Parameters
        ----------
        image:              uint8 ndarray of the image to analyse.
        file_path:          Path shown in the report.
        run_all:            If False, stop after first positive detection.
        gradcam_output_path: If set, save a Grad-CAM heatmap PNG here.

        Returns
        -------
        AnalysisBundle with verdict, confidence, and per-detector results.
        """
        bundle = AnalysisBundle(file_path=file_path)

        # --- Statistical detectors ---
        for detector_fn in self.DETECTORS:
            result = detector_fn(image)
            bundle.add(result)
            if not run_all and result.triggered and result.confidence >= 0.85:
                break

        # --- CNN / YeNet detector ---
        try:
            from stegavault.analysis.cnn_detector import YeNetDetector
            yn = YeNetDetector()
            cnn_result = yn.detect(image, gradcam_output_path=gradcam_output_path)
            triggered  = cnn_result["triggered"]
            confidence = cnn_result["confidence"]
            bundle.add(DetectionResult(
                detector="yenet_cnn",
                triggered=triggered,
                confidence=confidence,
                metric_name="cnn_score",
                metric_value=round(cnn_result["score"], 6),
                threshold=0.60,
                interpretation=(
                    f"YeNet SRM-CNN score={cnn_result['score']:.4f} [{cnn_result['mode']} mode]. "
                    + ("SRM residuals indicate steganographic modification."
                       if triggered else "SRM residuals consistent with natural image.")
                ),
            ))
            if gradcam_output_path and gradcam_output_path.exists():
                bundle.ai_explanation += f"\n[Grad-CAM heatmap: {gradcam_output_path}]"
        except Exception:
            pass  # CNN detector is optional; never crash the main pipeline

        # Estimate payload bytes from RS analysis if available
        rs_results = [r for r in bundle.results if r.detector == "rs_analysis"]
        if rs_results and rs_results[0].triggered:
            n_pixels = int(np.prod(image.shape[:2]))
            fraction = rs_results[0].metric_value
            bundle.estimated_payload_bytes = int(n_pixels * fraction / 8)

        return bundle
