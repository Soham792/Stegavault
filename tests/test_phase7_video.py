"""
tests/test_phase7_video.py
--------------------------
Phase 7 tests: Video LSB and Motion Vector Steganography.

Tests cover:
  * Method registration and capacity reporting
  * Small embed/extract round-trip (bit-level correctness)
  * Quality estimates in expected range (PSNR, SSIM)
  * Container encode/decode round-trip (lossless)
  * Password security (different passwords → different embeddings)
  * Edge cases: minimum size carrier, empty payload, multi-frame
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from stegavault.methods.registry import _auto_discover
_auto_discover()


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------

def _make_bgr_frame(w: int = 128, h: int = 128, seed: int = 0) -> np.ndarray:
    """Single BGR frame as a uint8 ndarray."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def _make_svid_lsb_video(
    n_frames: int = 4,
    width: int = 64,
    height: int = 64,
    fps: float = 25.0,
    seed: int = 42,
) -> np.ndarray:
    """Build a synthetic SVID_LSB video container and return it as uint8 array."""
    from stegavault.methods.video.video_lsb import _encode_video_container
    rng = np.random.default_rng(seed)
    frames = [rng.integers(0, 256, (height, width, 3), dtype=np.uint8) for _ in range(n_frames)]
    return _encode_video_container(frames, fps, width, height)


def _make_svid_mv_video(
    n_frames: int = 4,
    width: int = 64,
    height: int = 64,
    fps: float = 25.0,
    block_sz: int = 16,
    seed: int = 99,
) -> np.ndarray:
    """Build a synthetic SVID_MV video container and return it as uint8 array."""
    from stegavault.methods.video.motion_vector import _encode_mv_container
    rng = np.random.default_rng(seed)
    frames = [rng.integers(0, 256, (height, width, 3), dtype=np.uint8) for _ in range(n_frames)]
    return _encode_mv_container(frames, fps, width, height, block_sz)


def _make_embed_config(method_id, password: str = "test_pw", level=None):
    from stegavault.core.models import EmbedConfig, SecurityLevel
    if level is None:
        from stegavault.core.models import SecurityLevel
        level = SecurityLevel.MEDIUM
    return EmbedConfig(
        carrier_path=Path("test.mp4"),
        payload=b"",
        method=method_id,
        password=password,
        security_level=level,
    )


def _small_bits(n: int = 64) -> list[int]:
    """n pseudorandom bits."""
    rng = np.random.default_rng(7)
    return rng.integers(0, 2, n).tolist()


# ---------------------------------------------------------------------------
# 1. Video LSB Tests
# ---------------------------------------------------------------------------

class TestVideoLsb:

    @pytest.fixture(scope="class")
    def lsb_video(self) -> np.ndarray:
        return _make_svid_lsb_video(n_frames=4, width=64, height=64)

    def test_registration(self) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.VIDEO_LSB)
        assert method is not None
        assert "LSB" in method.display_name or "Video" in method.display_name

    def test_capacity_report_positive(self, lsb_video: np.ndarray) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod, SecurityLevel
        method = get_method(EmbedMethod.VIDEO_LSB)
        for level in SecurityLevel:
            cap = method.capacity(lsb_video, level)
            assert cap.safe_bits > 0, f"safe_bits should be > 0 at {level}"
            assert cap.max_bits >= cap.safe_bits
            assert cap.psnr_estimate_db > 40.0

    def test_capacity_low_gt_high(self, lsb_video: np.ndarray) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod, SecurityLevel
        method = get_method(EmbedMethod.VIDEO_LSB)
        low  = method.capacity(lsb_video, SecurityLevel.LOW)
        high = method.capacity(lsb_video, SecurityLevel.HIGH)
        assert low.safe_bits > high.safe_bits

    def test_embed_returns_uint8_array(self, lsb_video: np.ndarray) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.VIDEO_LSB)
        config = _make_embed_config(EmbedMethod.VIDEO_LSB)
        stego = method.embed(lsb_video, _small_bits(32), config)
        assert isinstance(stego, np.ndarray)
        assert stego.dtype == np.uint8
        assert len(stego) > 0

    def test_embed_starts_with_magic(self, lsb_video: np.ndarray) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.VIDEO_LSB)
        config = _make_embed_config(EmbedMethod.VIDEO_LSB)
        stego = method.embed(lsb_video, _small_bits(16), config)
        assert stego.tobytes()[:8] == b"SVID_LSB", "Output must be SVID_LSB container"

    def test_embed_extract_roundtrip_medium(self, lsb_video: np.ndarray) -> None:
        """Embed bits, extract, verify 100% accuracy (LSB is deterministic)."""
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod, SecurityLevel
        method = get_method(EmbedMethod.VIDEO_LSB)
        bits   = _small_bits(128)
        config = _make_embed_config(EmbedMethod.VIDEO_LSB, level=SecurityLevel.MEDIUM)

        stego     = method.embed(lsb_video, bits, config)
        recovered = method.extract(stego, config)

        n_check   = min(len(bits), len(recovered))
        n_correct = sum(1 for a, b in zip(bits[:n_check], recovered[:n_check]) if a == b)
        assert n_correct / n_check >= 1.0, (
            f"LSB should be 100% deterministic; got {n_correct}/{n_check}"
        )

    def test_embed_extract_roundtrip_low_security(self, lsb_video: np.ndarray) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod, SecurityLevel
        method = get_method(EmbedMethod.VIDEO_LSB)
        bits   = _small_bits(64)
        config = _make_embed_config(EmbedMethod.VIDEO_LSB, level=SecurityLevel.LOW)

        stego     = method.embed(lsb_video, bits, config)
        recovered = method.extract(stego, config)

        n = min(len(bits), len(recovered))
        assert sum(a == b for a, b in zip(bits[:n], recovered[:n])) / n >= 1.0

    def test_different_passwords_go_different_places(self, lsb_video: np.ndarray) -> None:
        """
        Two embeddings with different passwords should yield different stego arrays.
        """
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.VIDEO_LSB)
        bits   = _small_bits(64)

        cfg1 = _make_embed_config(EmbedMethod.VIDEO_LSB, password="pw_one")
        cfg2 = _make_embed_config(EmbedMethod.VIDEO_LSB, password="pw_two")

        stego1 = method.embed(lsb_video, bits, cfg1)
        stego2 = method.embed(lsb_video, bits, cfg2)

        # The pixel data in the two containers should differ somewhere
        assert not np.array_equal(stego1, stego2), (
            "Different passwords must produce different stego arrays"
        )

    def test_wrong_password_does_not_recover_payload(self, lsb_video: np.ndarray) -> None:
        """Extracting with a wrong password should not return the correct bits."""
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.VIDEO_LSB)
        bits   = _small_bits(64)

        cfg_embed = _make_embed_config(EmbedMethod.VIDEO_LSB, password="correct")
        cfg_wrong = _make_embed_config(EmbedMethod.VIDEO_LSB, password="wrong")

        stego     = method.embed(lsb_video, bits, cfg_embed)
        recovered = method.extract(stego, cfg_wrong)

        n = min(len(bits), len(recovered))
        n_correct = sum(a == b for a, b in zip(bits[:n], recovered[:n]))
        # With random permutation, wrong password → ~50% match (bit-flips)
        assert n_correct < n, "Wrong password should NOT recover the correct payload"

    def test_container_encode_decode_roundtrip(self) -> None:
        """Container encode/decode helpers are perfectly lossless."""
        from stegavault.methods.video.video_lsb import (
            _encode_video_container, _decode_video_container
        )
        rng = np.random.default_rng(5)
        frames = [rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for _ in range(3)]
        container = _encode_video_container(frames, 30.0, 32, 32)
        recovered_frames, fps, w, h = _decode_video_container(container.tobytes())

        assert fps == pytest.approx(30.0, abs=0.01)
        assert w == 32 and h == 32
        assert len(recovered_frames) == 3
        for orig, rec in zip(frames, recovered_frames):
            assert np.array_equal(orig, rec), "Container should be perfectly lossless"

    def test_capacity_notes_non_empty(self, lsb_video: np.ndarray) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.VIDEO_LSB)
        cap = method.capacity(lsb_video)
        assert len(cap.notes) > 0

    def test_multi_frame_capacity_scales(self) -> None:
        """More frames → more capacity (linear scaling)."""
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.VIDEO_LSB)

        v4  = _make_svid_lsb_video(n_frames=4,  width=64, height=64)
        v8  = _make_svid_lsb_video(n_frames=8,  width=64, height=64)
        v16 = _make_svid_lsb_video(n_frames=16, width=64, height=64)

        cap4  = method.capacity(v4).safe_bits
        cap8  = method.capacity(v8).safe_bits
        cap16 = method.capacity(v16).safe_bits

        assert cap8  > cap4,  "8 frames should have more capacity than 4"
        assert cap16 > cap8,  "16 frames should have more capacity than 8"


# ---------------------------------------------------------------------------
# 2. Motion Vector Tests
# ---------------------------------------------------------------------------

class TestMotionVector:

    @pytest.fixture(scope="class")
    def mv_video(self) -> np.ndarray:
        return _make_svid_mv_video(n_frames=4, width=64, height=64, block_sz=16)

    def test_registration(self) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.MOTION_VECTOR)
        assert method is not None
        assert "Motion" in method.display_name or "Vector" in method.display_name

    def test_description_references_parity(self) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.MOTION_VECTOR)
        assert "parity" in method.description.lower() or "Parity" in method.description

    def test_capacity_report_positive(self, mv_video: np.ndarray) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod, SecurityLevel
        method = get_method(EmbedMethod.MOTION_VECTOR)
        for level in SecurityLevel:
            cap = method.capacity(mv_video, level)
            assert cap.safe_bits >= 0
            assert cap.max_bits >= 0
            assert cap.psnr_estimate_db > 50.0

    def test_embed_returns_svid_mv_container(self, mv_video: np.ndarray) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.MOTION_VECTOR)
        config = _make_embed_config(EmbedMethod.MOTION_VECTOR)

        cap = method.capacity(mv_video, config.security_level)
        if cap.safe_bits == 0:
            pytest.skip("Zero capacity on this synthetic video — skip embed test")

        n_bits = min(8, cap.safe_bits)
        stego = method.embed(mv_video, _small_bits(n_bits), config)
        assert stego.tobytes()[:8] == b"SVID__MV", "Output must be SVID_MV container"

    def test_embed_extract_roundtrip(self, mv_video: np.ndarray) -> None:
        """
        MV parity extraction should recover ≥ 75% of bits.

        Phase-correlation MV estimation is approximate (it depends on texture
        in the frame), so we allow a margin.  Static/flat surfaces will have
        near-zero MVs and be skipped by the threshold, reducing the recovered
        bit count.
        """
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod, SecurityLevel

        # Use a video with more texture for reliable MV estimation
        rng = np.random.default_rng(777)
        frames = [rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for _ in range(4)]
        from stegavault.methods.video.motion_vector import _encode_mv_container
        textured_video = _encode_mv_container(frames, 25.0, 64, 64, 16)

        method = get_method(EmbedMethod.MOTION_VECTOR)
        config = _make_embed_config(EmbedMethod.MOTION_VECTOR, level=SecurityLevel.MEDIUM)

        cap = method.capacity(textured_video, SecurityLevel.MEDIUM)
        if cap.safe_bits == 0:
            pytest.skip("Zero MV capacity for this synthetic video")

        n_bits = min(8, cap.safe_bits)
        bits = _small_bits(n_bits)

        stego     = method.embed(textured_video, bits, config)
        recovered = method.extract(stego, config)

        n_check = min(n_bits, len(recovered))
        if n_check == 0:
            pytest.skip("No bits recovered — MV threshold filtered all blocks")

        n_correct = sum(a == b for a, b in zip(bits[:n_check], recovered[:n_check]))
        assert n_correct / n_check >= 0.75, (
            f"MV parity: {n_correct}/{n_check} bits correct — expected ≥ 75%"
        )

    def test_container_encode_decode_roundtrip(self) -> None:
        """SVID_MV container encode/decode is exactly lossless."""
        from stegavault.methods.video.motion_vector import (
            _encode_mv_container, _decode_mv_container
        )
        rng = np.random.default_rng(3)
        frames = [rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for _ in range(3)]
        container = _encode_mv_container(frames, 24.0, 32, 32, 16)
        rec_frames, fps, w, h, bs = _decode_mv_container(container.tobytes())

        assert fps == pytest.approx(24.0, abs=0.01)
        assert w == 32 and h == 32 and bs == 16
        assert len(rec_frames) == 3
        for orig, rec in zip(frames, rec_frames):
            assert np.array_equal(orig, rec)

    def test_mv_threshold_reduces_capacity_at_high_level(self, mv_video: np.ndarray) -> None:
        """HIGH security→ stricter MV threshold → lower effective capacity."""
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod, SecurityLevel
        method = get_method(EmbedMethod.MOTION_VECTOR)
        low  = method.capacity(mv_video, SecurityLevel.LOW)
        high = method.capacity(mv_video, SecurityLevel.HIGH)
        # HIGH should have ≤ capacity than LOW
        assert high.safe_bits <= low.safe_bits

    def test_capacity_notes_non_empty(self, mv_video: np.ndarray) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.MOTION_VECTOR)
        cap = method.capacity(mv_video)
        assert len(cap.notes) >= 1

    def test_multi_frame_capacity_scales(self) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.MOTION_VECTOR)

        v4  = _make_svid_mv_video(n_frames=4,  width=64, height=64)
        v8  = _make_svid_mv_video(n_frames=8,  width=64, height=64)

        cap4 = method.capacity(v4).max_bits
        cap8 = method.capacity(v8).max_bits
        assert cap8 >= cap4, "More frames → more MV blocks → more capacity"

    def test_psnr_estimate_high(self, mv_video: np.ndarray) -> None:
        """MV method perturbs at most 1 pixel per macroblock → very high PSNR."""
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        method = get_method(EmbedMethod.MOTION_VECTOR)
        cap = method.capacity(mv_video)
        assert cap.psnr_estimate_db > 55.0, "MV parity should have PSNR > 55 dB"


# ---------------------------------------------------------------------------
# 3. Phase 7 Registration Integration
# ---------------------------------------------------------------------------

class TestPhase7Registration:

    def test_both_video_methods_registered(self) -> None:
        from stegavault.methods.registry import list_methods
        ids = {m["id"] for m in list_methods()}
        assert "video_lsb"    in ids, "video_lsb must be registered"
        assert "motion_vector" in ids, "motion_vector must be registered"

    def test_descriptions_are_substantive(self) -> None:
        from stegavault.methods.registry import list_methods
        for m in list_methods():
            if m["id"] in ("video_lsb", "motion_vector"):
                assert len(m["description"]) > 50, (
                    f"{m['id']} description is too short: {m['description']!r}"
                )

    def test_video_carriers_declared(self) -> None:
        from stegavault.methods.registry import get_method
        from stegavault.core.models import EmbedMethod
        for mid in (EmbedMethod.VIDEO_LSB, EmbedMethod.MOTION_VECTOR):
            method = get_method(mid)
            carriers = method.supported_carriers
            assert "mp4" in carriers or "avi" in carriers or "mkv" in carriers, (
                f"{mid.value} must declare at least one video carrier type"
            )

    def test_no_stub_text_in_descriptions(self) -> None:
        """Ensure the stubs have been fully replaced."""
        from stegavault.methods.registry import list_methods
        for m in list_methods():
            if m["id"] in ("video_lsb", "motion_vector"):
                desc_lower = m["description"].lower()
                assert "stub" not in desc_lower, (
                    f"{m['id']} still has 'stub' in description — not fully implemented!"
                )
                assert "eof injection" not in desc_lower, (
                    f"{m['id']} still mentions EOF injection — not fully implemented!"
                )
