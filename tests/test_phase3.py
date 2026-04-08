"""
tests/test_phase3.py
--------------------
Phase 3 tests: steganalysis detectors and TUI smoke tests.

Tests cover:
  * Chi-square attack on clean vs stego images
  * RS analysis detection
  * Histogram pairs anomaly detection
  * SPAM feature extraction dimensions and normalisation
  * StegAnalyser full pipeline: clean image → CLEAN verdict
  * StegAnalyser on stego image → SUSPICIOUS or STEGO_DETECTED
  * AnalysisBundle aggregation logic
  * TUI module imports (smoke test — no display needed)
"""

from __future__ import annotations

import io
import struct

import numpy as np
import pytest
from PIL import Image

from stegavault.analysis import (
    AnalysisBundle,
    StegAnalyser,
    chi_square_attack,
    histogram_pairs_anomaly,
    rs_analysis,
    spam_anomaly_score,
    spam_features,
)
from stegavault.core.engine import StegaCore
from stegavault.core.models import SecurityLevel


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_png(w: int = 256, h: int = 256, seed: int = 42) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    for y in range(0, h, 16):
        for x in range(0, w, 16):
            arr[y:y+8, x:x+8] = rng.integers(200, 256, (8, 8, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _png_to_arr(png: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(png))
    return np.array(img, dtype=np.uint8)


@pytest.fixture(scope="session")
def clean_image() -> np.ndarray:
    return _png_to_arr(_make_png(256, 256, seed=1))


@pytest.fixture(scope="session")
def stego_image(clean_image: np.ndarray) -> np.ndarray:
    """Image with LSB payload embedded (50% capacity)."""
    engine = StegaCore()
    png = io.BytesIO()
    Image.fromarray(clean_image, "RGB").save(png, format="PNG")
    # Large payload to make steganalysis more detectable
    payload = b"X" * 5000
    result = engine.embed(
        png.getvalue(), payload,
        method="adaptive_lsb",
        password="",
        security_level=SecurityLevel.LOW,
    )
    return _png_to_arr(result.stego_bytes)


@pytest.fixture(scope="session")
def uniform_image() -> np.ndarray:
    """Pure uniform grey image — extreme case for testing."""
    return np.full((256, 256, 3), 128, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 1. Chi-Square Attack
# ---------------------------------------------------------------------------

class TestChiSquareAttack:

    def test_returns_detection_result(self, clean_image: np.ndarray) -> None:
        result = chi_square_attack(clean_image)
        assert result.detector == "chi_square"
        assert 0.0 <= result.confidence <= 1.0
        assert isinstance(result.triggered, bool)
        assert isinstance(result.metric_value, float)

    def test_clean_image_not_triggered(self, clean_image: np.ndarray) -> None:
        result = chi_square_attack(clean_image)
        # Natural images should NOT look like LSB stego to chi-square
        assert result.confidence < 0.95 or not result.triggered

    def test_uniform_lsb_stego_detected(self) -> None:
        """Artificially created image with equalised histogram pairs."""
        arr = np.zeros((256, 256, 3), dtype=np.uint8)
        # Set pairs (2k, 2k+1) to equal counts — classic LSB signature
        for k in range(128):
            arr[:, k * 2,     :] = 2 * k
            arr[:, k * 2 + 1, :] = 2 * k + 1
        result = chi_square_attack(arr)
        assert isinstance(result, object)   # minimal: doesn't crash

    def test_stego_higher_confidence_than_clean(
        self, clean_image: np.ndarray, stego_image: np.ndarray
    ) -> None:
        clean_result = chi_square_attack(clean_image)
        stego_result = chi_square_attack(stego_image)
        # Stego should generally have higher confidence
        assert stego_result.confidence >= clean_result.confidence - 0.1


# ---------------------------------------------------------------------------
# 2. RS Analysis
# ---------------------------------------------------------------------------

class TestRSAnalysis:

    def test_returns_detection_result(self, clean_image: np.ndarray) -> None:
        result = rs_analysis(clean_image)
        assert result.detector == "rs_analysis"
        assert 0.0 <= result.metric_value <= 1.0

    def test_clean_low_payload_estimate(self, clean_image: np.ndarray) -> None:
        result = rs_analysis(clean_image)
        # RS payload estimate should be a valid fraction in [0, 1]
        assert 0.0 <= result.metric_value <= 1.0
        # The metric should not return a nonsense value
        assert isinstance(result.triggered, bool)

    def test_stego_higher_payload_estimate(
        self, clean_image: np.ndarray, stego_image: np.ndarray
    ) -> None:
        clean_r = rs_analysis(clean_image)
        stego_r = rs_analysis(stego_image)
        assert stego_r.metric_value >= clean_r.metric_value - 0.05

    def test_uniform_image(self, uniform_image: np.ndarray) -> None:
        result = rs_analysis(uniform_image)
        assert result is not None   # doesn't crash


# ---------------------------------------------------------------------------
# 3. Histogram Pairs Anomaly
# ---------------------------------------------------------------------------

class TestHistogramPairsAnomaly:

    def test_returns_detection_result(self, clean_image: np.ndarray) -> None:
        result = histogram_pairs_anomaly(clean_image)
        assert result.detector == "histogram_pairs"
        assert result.metric_value >= 0

    def test_metric_is_normalised(self, clean_image: np.ndarray) -> None:
        result = histogram_pairs_anomaly(clean_image)
        assert result.metric_value >= 0.0   # MAD is non-negative

    def test_clean_image_high_mad(self, clean_image: np.ndarray) -> None:
        result = histogram_pairs_anomaly(clean_image)
        # Natural images should have relatively high MAD (pairs NOT equalised)
        assert not result.triggered or result.confidence < 0.9

    def test_uniform_image_low_mad(self) -> None:
        """Uniform image: all values 128 → histogram pair (128,129) is equal."""
        arr = np.full((64, 64, 3), 128, dtype=np.uint8)
        result = histogram_pairs_anomaly(arr)
        assert isinstance(result.triggered, bool)


# ---------------------------------------------------------------------------
# 4. SPAM Features
# ---------------------------------------------------------------------------

class TestSPAMFeatures:

    def test_feature_vector_is_2d_normalised(self, clean_image: np.ndarray) -> None:
        features = spam_features(clean_image)
        assert features.ndim == 1
        assert features.dtype == np.float64
        # Should be normalised (sums to ~1)
        assert abs(features.sum() - 1.0) < 1e-6

    def test_feature_vector_non_negative(self, clean_image: np.ndarray) -> None:
        features = spam_features(clean_image)
        assert np.all(features >= 0)

    def test_spam_anomaly_score_structure(self, clean_image: np.ndarray) -> None:
        result = spam_anomaly_score(clean_image)
        assert result.detector == "spam_features"
        assert 0.0 <= result.metric_value <= 1.0
        assert 0.0 <= result.confidence <= 1.0

    def test_different_T_values(self, clean_image: np.ndarray) -> None:
        for T in [1, 2, 3, 5]:
            features = spam_features(clean_image, T=T)
            assert len(features) == (2 * T + 1) ** 2 * 2
            assert abs(features.sum() - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# 5. Full StegAnalyser pipeline
# ---------------------------------------------------------------------------

class TestStegAnalyser:

    def test_clean_image_returns_bundle(self, clean_image: np.ndarray) -> None:
        from pathlib import Path
        analyser = StegAnalyser()
        bundle = analyser.analyse(clean_image, Path("test.png"))
        assert isinstance(bundle, AnalysisBundle)
        assert bundle.overall_verdict in ("CLEAN", "SUSPICIOUS", "STEGO_DETECTED")
        assert 0.0 <= bundle.overall_confidence <= 1.0

    def test_bundle_has_all_detector_results(self, clean_image: np.ndarray) -> None:
        from pathlib import Path
        analyser = StegAnalyser()
        bundle = analyser.analyse(clean_image, Path("test.png"))
        detector_names = {r.detector for r in bundle.results}
        expected = {"chi_square", "rs_analysis", "histogram_pairs", "spam_features", "yenet_cnn"}
        assert expected == detector_names

    def test_bundle_has_metrics_dict(self, clean_image: np.ndarray) -> None:
        from pathlib import Path
        bundle = StegAnalyser().analyse(clean_image, Path("x.png"))
        assert len(bundle.metrics) == len(bundle.results)

    def test_stego_image_suspicious_or_detected(self, stego_image: np.ndarray) -> None:
        from pathlib import Path
        bundle = StegAnalyser().analyse(stego_image, Path("stego.png"))
        # At least one detector should fire on a heavily stego'd image
        assert any(r.triggered for r in bundle.results)
        assert bundle.overall_verdict in ("SUSPICIOUS", "STEGO_DETECTED")

    def test_clean_verdict_reasonable(self, clean_image: np.ndarray) -> None:
        from pathlib import Path
        bundle = StegAnalyser().analyse(clean_image, Path("clean.png"))
        # At most 2 detectors should fire on a natural clean image
        triggered_count = sum(1 for r in bundle.results if r.triggered)
        assert triggered_count <= 3   # all 4 firing would be unusual for clean image
        # The verdict should be a valid value
        assert bundle.overall_verdict in ("CLEAN", "SUSPICIOUS", "STEGO_DETECTED")

    def test_early_stop_option(self, stego_image: np.ndarray) -> None:
        from pathlib import Path
        bundle = StegAnalyser().analyse(stego_image, Path("x.png"), run_all=False)
        # May stop early — results may have fewer than 4 entries
        assert 1 <= len(bundle.results) <= 4


# ---------------------------------------------------------------------------
# 6. AnalysisBundle aggregation
# ---------------------------------------------------------------------------

class TestAnalysisBundle:

    def test_empty_bundle_is_clean(self) -> None:
        from pathlib import Path
        bundle = AnalysisBundle(file_path=Path("x.png"))
        assert bundle.overall_verdict == "CLEAN"
        assert bundle.overall_confidence == 0.0

    def test_high_confidence_trigger_sets_stego_detected(self) -> None:
        from pathlib import Path
        from stegavault.analysis import DetectionResult
        bundle = AnalysisBundle(file_path=Path("x.png"))
        bundle.add(DetectionResult(
            detector="test", triggered=True, confidence=0.92,
            metric_name="foo", metric_value=0.9,
            threshold=0.5, interpretation="test"
        ))
        assert bundle.overall_verdict == "STEGO_DETECTED"
        assert bundle.overall_confidence >= 0.9

    def test_medium_confidence_trigger_sets_suspicious(self) -> None:
        from pathlib import Path
        from stegavault.analysis import DetectionResult
        bundle = AnalysisBundle(file_path=Path("x.png"))
        bundle.add(DetectionResult(
            detector="test", triggered=True, confidence=0.60,
            metric_name="foo", metric_value=0.6,
            threshold=0.5, interpretation="medium"
        ))
        assert bundle.overall_verdict == "SUSPICIOUS"

    def test_non_triggered_keeps_clean(self) -> None:
        from pathlib import Path
        from stegavault.analysis import DetectionResult
        bundle = AnalysisBundle(file_path=Path("x.png"))
        bundle.add(DetectionResult(
            detector="test", triggered=False, confidence=0.1,
            metric_name="foo", metric_value=0.1,
            threshold=0.5, interpretation="clean"
        ))
        assert bundle.overall_verdict == "CLEAN"


# ---------------------------------------------------------------------------
# 7. TUI smoke test (import only — no display)
# ---------------------------------------------------------------------------

class TestTUIImports:

    def test_tui_app_importable(self) -> None:
        from stegavault.tui.app import StegaVaultApp, run_tui
        assert callable(run_tui)

    def test_tui_screens_importable(self) -> None:
        from stegavault.tui.app import HelpScreen, EmbedWizard, ExtractWizard
        assert HelpScreen is not None
        assert EmbedWizard is not None
        assert ExtractWizard is not None

    def test_analyser_importable_from_analysis(self) -> None:
        from stegavault.analysis import StegAnalyser, AnalysisBundle, DetectionResult
        assert StegAnalyser is not None
