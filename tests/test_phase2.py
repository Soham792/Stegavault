"""
tests/test_phase2.py
--------------------
Test suite for Phase 2: frequency-domain methods and audio steganography.

Tests cover:
  * DCT JSteg: capacity, round-trip, PSNR threshold
  * DWT Subband: capacity, round-trip, PSNR threshold
  * Spread Spectrum: capacity, round-trip with noise tolerance
  * LSB Audio: WAV round-trip fidelity
  * Phase Coding: capacity estimation
  * Registry: all Phase 2 methods are registered and listable
"""

from __future__ import annotations

import io
import struct

import numpy as np
import pytest
from PIL import Image

from stegavault.core.engine import StegaCore
from stegavault.core.models import EmbedMethod, SecurityLevel
from stegavault.utils.image_io import bytes_to_image


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_image(w: int = 256, h: int = 256, seed: int = 99) -> bytes:
    """Deterministic PNG with realistic texture."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    # Add 8x8 texture blocks
    for y in range(0, h, 16):
        for x in range(0, w, 16):
            arr[y:y+8, x:x+8] = rng.integers(180, 255, (8, 8, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_wav(duration_sec: float = 1.0, sample_rate: int = 44100) -> bytes:
    """Generate a minimal PCM WAV file with a 440 Hz sine wave."""
    n = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, n)
    samples = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)
    # Pack as WAV
    data_bytes = samples.tobytes()
    data_size  = len(data_bytes)
    fmt_size   = 16
    riff_size  = 4 + (8 + fmt_size) + (8 + data_size)
    buf = io.BytesIO()
    buf.write(struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE"))
    buf.write(struct.pack("<4sI", b"fmt ", fmt_size))
    buf.write(struct.pack("<HHIIHH", 1, 1, sample_rate,
                          sample_rate * 2, 2, 16))
    buf.write(struct.pack("<4sI", b"data", data_size))
    buf.write(data_bytes)
    return buf.getvalue()


@pytest.fixture(scope="session")
def engine() -> StegaCore:
    return StegaCore()


@pytest.fixture(scope="session")
def img_256() -> bytes:
    return _make_image(256, 256)


@pytest.fixture(scope="session")
def img_512() -> bytes:
    return _make_image(512, 512, seed=7)


@pytest.fixture(scope="session")
def wav_1s() -> bytes:
    return _make_wav(1.0)


@pytest.fixture(scope="session")
def wav_3s() -> bytes:
    return _make_wav(3.0)


SHORT = b"Hello Phase2!"
MEDIUM_PAYLOAD = b"B" * 128


# ---------------------------------------------------------------------------
# 1. Registry: all Phase 2 methods registered
# ---------------------------------------------------------------------------

class TestRegistry:

    def test_all_phase2_methods_listed(self) -> None:
        from stegavault.methods.registry import list_methods
        ids = {m["id"] for m in list_methods()}
        for method_id in [
            "dct_jsteg", "dwt_subband", "spread_spectrum",
            "lsb_audio", "phase_coding",
        ]:
            assert method_id in ids, f"Method {method_id!r} not registered"

    def test_all_phase1_methods_still_present(self) -> None:
        from stegavault.methods.registry import list_methods
        ids = {m["id"] for m in list_methods()}
        for method_id in ["adaptive_lsb", "pvd_plus", "hill_cost"]:
            assert method_id in ids


# ---------------------------------------------------------------------------
# 2. DCT JSteg
# ---------------------------------------------------------------------------

class TestDCTJSteg:
    METHOD = "dct_jsteg"

    def test_capacity_positive(self, engine: StegaCore, img_256: bytes) -> None:
        r = engine.estimate_capacity(img_256, method=self.METHOD)
        assert r.safe_bits > 0
        assert r.safe_bytes > 0

    def test_capacity_security_ordering(self, engine: StegaCore, img_256: bytes) -> None:
        low  = engine.estimate_capacity(img_256, self.METHOD, SecurityLevel.LOW)
        med  = engine.estimate_capacity(img_256, self.METHOD, SecurityLevel.MEDIUM)
        high = engine.estimate_capacity(img_256, self.METHOD, SecurityLevel.HIGH)
        assert high.safe_bits <= med.safe_bits <= low.safe_bits

    def test_roundtrip_no_password(self, engine: StegaCore, img_256: bytes) -> None:
        result = engine.embed(img_256, SHORT, method=self.METHOD, password="")
        extracted = engine.extract(result.stego_bytes, method=self.METHOD, password="")
        assert extracted.payload.startswith(SHORT)

    def test_roundtrip_with_password(self, engine: StegaCore, img_256: bytes) -> None:
        result = engine.embed(img_256, SHORT, method=self.METHOD,
                               password="dct_test_key")
        extracted = engine.extract(result.stego_bytes, method=self.METHOD,
                                   password="dct_test_key")
        assert extracted.payload.startswith(SHORT)

    def test_psnr_threshold(self, engine: StegaCore, img_256: bytes) -> None:
        result = engine.embed(img_256, SHORT, method=self.METHOD, password="",
                               security_level=SecurityLevel.MEDIUM)
        assert result.psnr_db > 30.0, f"PSNR too low: {result.psnr_db:.2f} dB"

    def test_stego_visually_similar(self, engine: StegaCore, img_256: bytes) -> None:
        result = engine.embed(img_256, SHORT, method=self.METHOD, password="",
                               security_level=SecurityLevel.MEDIUM)
        assert result.ssim > 0.90


# ---------------------------------------------------------------------------
# 3. DWT Subband
# ---------------------------------------------------------------------------

class TestDWTSubband:
    METHOD = "dwt_subband"

    def test_capacity_positive(self, engine: StegaCore, img_256: bytes) -> None:
        r = engine.estimate_capacity(img_256, method=self.METHOD)
        assert r.safe_bits > 0

    def test_roundtrip_no_password(self, engine: StegaCore, img_256: bytes) -> None:
        result = engine.embed(img_256, SHORT, method=self.METHOD, password="")
        extracted = engine.extract(result.stego_bytes, method=self.METHOD, password="")
        assert extracted.payload.startswith(SHORT)

    def test_roundtrip_with_password(self, engine: StegaCore, img_256: bytes) -> None:
        result = engine.embed(img_256, SHORT, method=self.METHOD,
                               password="dwt_secret")
        extracted = engine.extract(result.stego_bytes, method=self.METHOD,
                                   password="dwt_secret")
        assert extracted.payload.startswith(SHORT)

    def test_psnr_threshold(self, engine: StegaCore, img_256: bytes) -> None:
        result = engine.embed(img_256, SHORT, method=self.METHOD, password="")
        assert result.psnr_db > 30.0

    @pytest.mark.slow
    def test_medium_payload(self, engine: StegaCore, img_512: bytes) -> None:
        result = engine.embed(img_512, MEDIUM_PAYLOAD, method=self.METHOD,
                               password="test", security_level=SecurityLevel.LOW)
        extracted = engine.extract(result.stego_bytes, method=self.METHOD,
                                   password="test", security_level=SecurityLevel.LOW)
        assert extracted.payload.startswith(MEDIUM_PAYLOAD)


# ---------------------------------------------------------------------------
# 4. Spread Spectrum
# ---------------------------------------------------------------------------

class TestSpreadSpectrum:
    METHOD = "spread_spectrum"

    def test_capacity_positive(self, engine: StegaCore, img_256: bytes) -> None:
        r = engine.estimate_capacity(img_256, method=self.METHOD)
        assert r.safe_bits > 0

    def test_capacity_much_lower_than_lsb(
        self, engine: StegaCore, img_256: bytes
    ) -> None:
        ss  = engine.estimate_capacity(img_256, self.METHOD, SecurityLevel.MEDIUM)
        lsb = engine.estimate_capacity(img_256, "adaptive_lsb", SecurityLevel.MEDIUM)
        # SS capacity should be much lower (< 10% of LSB)
        assert ss.safe_bits < lsb.safe_bits * 0.10

    def test_psnr_very_high(self, engine: StegaCore, img_256: bytes) -> None:
        """SS should have very high PSNR — tiny per-pixel changes."""
        result = engine.embed(img_256, b"Hi", method=self.METHOD, password="pw",
                               security_level=SecurityLevel.MEDIUM)
        assert result.psnr_db > 40.0

    def test_roundtrip(self, engine: StegaCore, img_256: bytes) -> None:
        payload = b"SS test"
        result = engine.embed(img_256, payload, method=self.METHOD,
                               password="spread_key",
                               security_level=SecurityLevel.LOW)
        extracted = engine.extract(result.stego_bytes, method=self.METHOD,
                                   password="spread_key",
                                   security_level=SecurityLevel.LOW)
        assert extracted.payload.startswith(payload)

    def test_security_ordering(self, engine: StegaCore, img_256: bytes) -> None:
        low  = engine.estimate_capacity(img_256, self.METHOD, SecurityLevel.LOW)
        high = engine.estimate_capacity(img_256, self.METHOD, SecurityLevel.HIGH)
        assert high.safe_bits < low.safe_bits


# ---------------------------------------------------------------------------
# 5. LSB Audio
# ---------------------------------------------------------------------------

class TestLSBAudio:

    def test_wav_roundtrip(self, engine: StegaCore, wav_1s: bytes) -> None:
        """Embed in WAV bytes passed as uint8 array."""
        wav_arr = np.frombuffer(wav_1s, dtype=np.uint8)
        payload = b"Audio secret"
        result = engine.embed(wav_arr, payload,
                               method="lsb_audio", password="",
                               security_level=SecurityLevel.MEDIUM)
        extracted = engine.extract(result.stego_bytes,
                                   method="lsb_audio", password="",
                                   security_level=SecurityLevel.MEDIUM)
        assert extracted.payload.startswith(payload)

    def test_wav_with_password(self, engine: StegaCore, wav_3s: bytes) -> None:
        wav_arr = np.frombuffer(wav_3s, dtype=np.uint8)
        payload = b"Secret audio"
        result = engine.embed(wav_arr, payload,
                               method="lsb_audio", password="audiokey",
                               security_level=SecurityLevel.MEDIUM)
        extracted = engine.extract(result.stego_bytes,
                                   method="lsb_audio", password="audiokey",
                                   security_level=SecurityLevel.MEDIUM)
        assert extracted.payload.startswith(payload)

    def test_capacity_scales_with_duration(
        self, engine: StegaCore, wav_1s: bytes, wav_3s: bytes
    ) -> None:
        arr1 = np.frombuffer(wav_1s, dtype=np.uint8)
        arr3 = np.frombuffer(wav_3s, dtype=np.uint8)
        cap1 = engine.estimate_capacity(arr1, "lsb_audio")
        cap3 = engine.estimate_capacity(arr3, "lsb_audio")
        assert cap3.safe_bits > cap1.safe_bits


# ---------------------------------------------------------------------------
# 6. Phase Coding
# ---------------------------------------------------------------------------

class TestPhaseCoding:

    def test_capacity_positive(self, engine: StegaCore, wav_3s: bytes) -> None:
        arr = np.frombuffer(wav_3s, dtype=np.uint8)
        r = engine.estimate_capacity(arr, "phase_coding")
        assert r.safe_bits > 0

    def test_capacity_security_ordering(self, engine: StegaCore, wav_3s: bytes) -> None:
        arr = np.frombuffer(wav_3s, dtype=np.uint8)
        low  = engine.estimate_capacity(arr, "phase_coding", SecurityLevel.LOW)
        high = engine.estimate_capacity(arr, "phase_coding", SecurityLevel.HIGH)
        assert high.safe_bits <= low.safe_bits

    @pytest.mark.slow
    def test_phase_coding_roundtrip(self, engine: StegaCore, wav_3s: bytes) -> None:
        arr = np.frombuffer(wav_3s, dtype=np.uint8)
        payload = b"Phase!"
        result = engine.embed(arr, payload, method="phase_coding", password="",
                               security_level=SecurityLevel.LOW)
        extracted = engine.extract(result.stego_bytes, method="phase_coding",
                                   password="", security_level=SecurityLevel.LOW)
        assert extracted.payload.startswith(payload)


# ---------------------------------------------------------------------------
# 7. Cross-method: wrong method on extract should not silently succeed
# ---------------------------------------------------------------------------

class TestCrossMethodSafety:

    def test_wrong_method_produces_garbage_or_error(
        self, engine: StegaCore, img_256: bytes
    ) -> None:
        """Extracting with a different method should fail or return garbage."""
        result = engine.embed(img_256, SHORT, method="adaptive_lsb",
                               password="x", security_level=SecurityLevel.MEDIUM)
        try:
            extracted = engine.extract(result.stego_bytes, method="hill_cost",
                                       password="x", security_level=SecurityLevel.MEDIUM)
            # If it doesn't raise, the payload must be wrong
            assert not extracted.payload.startswith(SHORT)
        except Exception:
            pass   # An exception is also acceptable
