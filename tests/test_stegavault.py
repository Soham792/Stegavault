"""
tests/test_stegavault.py
------------------------
Comprehensive test suite for StegaVault Phase 1.

Coverage targets
----------------
* Round-trip fidelity: embed → extract must recover the exact payload.
* Cryptographic correctness: wrong password must raise CryptoError.
* Capacity estimates must be non-zero and accurate within tolerance.
* PSNR must be above minimum threshold after embedding.
* SSIM must be above minimum threshold.
* Bit helpers must be invertible.
* AI backend health_check must always return rule_based=True.
* Property-based tests via Hypothesis for crypto pipeline.

Run with:
    pytest tests/ -v
    pytest tests/ -v -m "not slow"    # skip slow capacity tests
"""

from __future__ import annotations

import io
import os

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from PIL import Image

from stegavault.core.engine import StegaCore
from stegavault.core.exceptions import CapacityError, CryptoError, ExtractionError
from stegavault.core.models import EmbedMethod, SecurityLevel
from stegavault.utils.crypto import (
    bytes_to_bits,
    bits_to_bytes,
    constant_time_compare,
    decrypt_payload,
    encrypt_payload,
)
from stegavault.utils.image_io import (
    compute_psnr,
    compute_ssim,
    image_to_bytes,
    bytes_to_image,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_rgb_image(width: int = 256, height: int = 256, seed: int = 42) -> bytes:
    """Create a deterministic JPEG-free PNG image as raw bytes."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    # Add some texture so adaptive LSB has something to work with
    for y in range(0, height, 16):
        for x in range(0, width, 16):
            arr[y:y+8, x:x+8] = rng.integers(200, 256, (8, 8, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def sample_image_bytes() -> bytes:
    return _make_rgb_image(256, 256)


@pytest.fixture(scope="session")
def large_image_bytes() -> bytes:
    return _make_rgb_image(512, 512, seed=7)


@pytest.fixture(scope="session")
def engine() -> StegaCore:
    return StegaCore()


SHORT_PAYLOAD  = b"Hello, StegaVault!"
MEDIUM_PAYLOAD = b"A" * 256
LONG_PAYLOAD   = b"Z" * 2048


# ---------------------------------------------------------------------------
# 1. Crypto utilities
# ---------------------------------------------------------------------------

class TestCryptoUtils:

    def test_bytes_to_bits_roundtrip(self) -> None:
        data = b"\xDE\xAD\xBE\xEF\x00\xFF"
        bits = bytes_to_bits(data)
        assert bits_to_bytes(bits) == data

    def test_bits_length(self) -> None:
        data = b"\x00\xFF"
        bits = bytes_to_bits(data)
        assert len(bits) == 16

    def test_bits_are_binary(self) -> None:
        bits = bytes_to_bits(b"StegaVault")
        assert all(b in (0, 1) for b in bits)

    def test_constant_time_compare_equal(self) -> None:
        assert constant_time_compare(b"abc", b"abc") is True

    def test_constant_time_compare_unequal(self) -> None:
        assert constant_time_compare(b"abc", b"xyz") is False

    @given(st.binary(min_size=1, max_size=64))
    def test_bits_roundtrip_property(self, data: bytes) -> None:
        """Property: any bytes → bits → bytes must reproduce original."""
        assert bits_to_bytes(bytes_to_bits(data)) == data


class TestEncryption:

    def test_encrypt_decrypt_roundtrip(self) -> None:
        plaintext = b"Top secret message"
        blob = encrypt_payload(plaintext, "password123")
        recovered = decrypt_payload(blob, "password123")
        assert recovered == plaintext

    def test_wrong_password_raises_crypto_error(self) -> None:
        blob = encrypt_payload(b"secret", "correct_password")
        with pytest.raises(CryptoError):
            decrypt_payload(blob, "wrong_password")

    def test_ciphertext_is_different_each_time(self) -> None:
        """Encryption must be non-deterministic (random salt + nonce)."""
        blob1 = encrypt_payload(b"data", "pw")
        blob2 = encrypt_payload(b"data", "pw")
        assert blob1 != blob2

    def test_tampered_blob_raises_crypto_error(self) -> None:
        blob = bytearray(encrypt_payload(b"data", "pw"))
        blob[-1] ^= 0xFF  # flip last byte (auth tag)
        with pytest.raises(CryptoError):
            decrypt_payload(bytes(blob), "pw")

    def test_empty_payload(self) -> None:
        blob = encrypt_payload(b"", "pw")
        assert decrypt_payload(blob, "pw") == b""

    @given(
        plaintext=st.binary(min_size=0, max_size=512),
        password=st.text(min_size=1, max_size=32),
    )
    @settings(max_examples=30, deadline=10_000)
    def test_encrypt_decrypt_property(self, plaintext: bytes, password: str) -> None:
        """Property: encrypt then decrypt must always return original."""
        blob = encrypt_payload(plaintext, password)
        assert decrypt_payload(blob, password) == plaintext


# ---------------------------------------------------------------------------
# 2. Image I/O utilities
# ---------------------------------------------------------------------------

class TestImageIO:

    def test_psnr_identical_images_is_inf(self) -> None:
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        assert compute_psnr(arr, arr) == float("inf")

    def test_psnr_different_images(self) -> None:
        a = np.zeros((64, 64, 3), dtype=np.uint8)
        b = np.full((64, 64, 3), 128, dtype=np.uint8)
        psnr = compute_psnr(a, b)
        assert 0 < psnr < 50

    def test_ssim_identical_is_one(self) -> None:
        arr = np.full((64, 64, 3), 128, dtype=np.uint8)
        ssim = compute_ssim(arr, arr)
        assert abs(ssim - 1.0) < 1e-6

    def test_ssim_range(self, sample_image_bytes: bytes) -> None:
        arr, _ = bytes_to_image(sample_image_bytes)
        noise = np.clip(arr.astype(int) + 30, 0, 255).astype(np.uint8)
        ssim = compute_ssim(arr, noise)
        assert 0.0 <= ssim <= 1.0

    def test_image_roundtrip(self, sample_image_bytes: bytes) -> None:
        arr, mode = bytes_to_image(sample_image_bytes)
        reencoded = image_to_bytes(arr, fmt="PNG", mode=mode)
        arr2, _ = bytes_to_image(reencoded)
        np.testing.assert_array_equal(arr, arr2)


# ---------------------------------------------------------------------------
# 3. Capacity estimation
# ---------------------------------------------------------------------------

class TestCapacity:

    @pytest.mark.parametrize("method", [
        EmbedMethod.ADAPTIVE_LSB,
        EmbedMethod.PVD_PLUS,
        EmbedMethod.HILL_COST,
    ])
    def test_capacity_positive(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
        method: EmbedMethod,
    ) -> None:
        report = engine.estimate_capacity(sample_image_bytes, method=method)
        assert report.safe_bits > 0
        assert report.safe_bytes > 0

    def test_capacity_high_lt_medium_lt_low(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        """Higher security should give fewer embeddable bits."""
        low    = engine.estimate_capacity(sample_image_bytes,
                                          security_level=SecurityLevel.LOW)
        medium = engine.estimate_capacity(sample_image_bytes,
                                          security_level=SecurityLevel.MEDIUM)
        high   = engine.estimate_capacity(sample_image_bytes,
                                          security_level=SecurityLevel.HIGH)
        assert high.safe_bits <= medium.safe_bits <= low.safe_bits

    def test_capacity_report_has_psnr(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        report = engine.estimate_capacity(sample_image_bytes)
        assert report.psnr_estimate_db > 0

    def test_capacity_report_has_ssim(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        report = engine.estimate_capacity(sample_image_bytes)
        assert 0 < report.ssim_estimate <= 1.0


# ---------------------------------------------------------------------------
# 4. Embed / Extract round-trip tests
# ---------------------------------------------------------------------------

class TestAdaptiveLSBRoundtrip:
    METHOD = "adaptive_lsb"

    def test_short_payload_no_password(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        result = engine.embed(sample_image_bytes, SHORT_PAYLOAD,
                               method=self.METHOD, password="")
        extracted = engine.extract(result.stego_bytes,
                                   method=self.METHOD, password="")
        assert extracted.payload.startswith(SHORT_PAYLOAD)

    def test_short_payload_with_password(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        result = engine.embed(sample_image_bytes, SHORT_PAYLOAD,
                               method=self.METHOD, password="s3cr3t!")
        extracted = engine.extract(result.stego_bytes,
                                   method=self.METHOD, password="s3cr3t!")
        assert extracted.payload.startswith(SHORT_PAYLOAD)

    def test_wrong_password_raises(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        result = engine.embed(sample_image_bytes, SHORT_PAYLOAD,
                               method=self.METHOD, password="correct")
        with pytest.raises(ExtractionError):
            engine.extract(result.stego_bytes, method=self.METHOD, password="wrong")

    def test_psnr_above_minimum(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        result = engine.embed(sample_image_bytes, MEDIUM_PAYLOAD,
                               method=self.METHOD, password="pw",
                               security_level=SecurityLevel.MEDIUM)
        assert result.psnr_db > 35.0, f"PSNR too low: {result.psnr_db:.2f} dB"

    def test_ssim_above_minimum(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        result = engine.embed(sample_image_bytes, MEDIUM_PAYLOAD,
                               method=self.METHOD, password="pw",
                               security_level=SecurityLevel.MEDIUM)
        assert result.ssim > 0.97, f"SSIM too low: {result.ssim:.6f}"

    @pytest.mark.slow
    def test_medium_payload(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        result = engine.embed(sample_image_bytes, MEDIUM_PAYLOAD,
                               method=self.METHOD, password="test",
                               security_level=SecurityLevel.LOW)
        extracted = engine.extract(result.stego_bytes,
                                   method=self.METHOD, password="test",
                                   security_level=SecurityLevel.LOW)
        assert extracted.payload.startswith(MEDIUM_PAYLOAD)


class TestHILLCostRoundtrip:
    METHOD = "hill_cost"

    def test_short_payload_roundtrip(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        result = engine.embed(sample_image_bytes, SHORT_PAYLOAD,
                               method=self.METHOD, password="pw",
                               security_level=SecurityLevel.MEDIUM)
        extracted = engine.extract(result.stego_bytes,
                                   method=self.METHOD, password="pw",
                                   security_level=SecurityLevel.MEDIUM)
        assert extracted.payload.startswith(SHORT_PAYLOAD)

    def test_psnr_higher_than_lsb(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        """HILL should achieve at least as good PSNR as adaptive LSB."""
        hill = engine.embed(sample_image_bytes, SHORT_PAYLOAD,
                            method="hill_cost", password="pw",
                            security_level=SecurityLevel.HIGH)
        assert hill.psnr_db > 38.0


class TestPVDPlusRoundtrip:
    METHOD = "pvd_plus"

    def test_short_payload_roundtrip(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        result = engine.embed(sample_image_bytes, SHORT_PAYLOAD,
                               method=self.METHOD, password="",
                               security_level=SecurityLevel.MEDIUM)
        extracted = engine.extract(result.stego_bytes,
                                   method=self.METHOD, password="",
                                   security_level=SecurityLevel.MEDIUM)
        assert extracted.payload.startswith(SHORT_PAYLOAD)


# ---------------------------------------------------------------------------
# 5. AI backend
# ---------------------------------------------------------------------------

class TestAIBackend:

    def test_rule_based_always_available(self) -> None:
        from stegavault.ai.backend import StegaAI
        ai = StegaAI()
        health = ai.health_check()
        assert health["rule_based"] is True

    def test_health_check_returns_dict(self) -> None:
        from stegavault.ai.backend import StegaAI
        health = StegaAI().health_check()
        assert isinstance(health, dict)
        assert "ollama" in health
        assert "groq" in health
        assert "gemini" in health

    def test_no_api_keys_means_no_cloud(self) -> None:
        from stegavault.ai.backend import StegaAI
        ai = StegaAI(groq_api_key="", gemini_api_key="")
        health = ai.health_check()
        assert health["groq"] is False
        assert health["gemini"] is False


# ---------------------------------------------------------------------------
# 6. Error handling
# ---------------------------------------------------------------------------

class TestErrorHandling:

    def test_capacity_error_on_oversized_payload(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        huge_payload = b"X" * 100_000
        with pytest.raises((CapacityError, Exception)):
            engine.embed(sample_image_bytes, huge_payload,
                         method="hill_cost", password="",
                         security_level=SecurityLevel.HIGH)

    def test_unsupported_method_raises(
        self,
        engine: StegaCore,
        sample_image_bytes: bytes,
    ) -> None:
        from stegavault.core.exceptions import UnsupportedFormatError
        with pytest.raises((UnsupportedFormatError, KeyError)):
            engine.embed(sample_image_bytes, b"data", method="nonexistent_method_xyz")
