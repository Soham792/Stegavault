"""
tests/test_phase8_advanced.py
-------------------------------
Comprehensive test suite for the 6 Phase 8 enhancements:

  1. Network steganography (TCP ISN covert channel)
  2. HILL + STC (Syndrome-Trellis Coding) embedding
  3. Rust zero-copy numpy API shim verification
  4. YeNet CNN steganalysis detector
  5. H.264 NAL unit SEI steganography
  6. WASM / Pyodide bridge

Each section is self-contained.  Run with:
    pytest tests/test_phase8_advanced.py -v
"""

from __future__ import annotations

import base64
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rgb_image(h: int = 64, w: int = 64, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


def _gray_image(h: int = 64, w: int = 64, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w), dtype=np.uint8)


def _make_pcap_with_syn_packets(n_syns: int = 20) -> bytes:
    """
    Build a minimal valid pcap file containing *n_syns* TCP SYN packets.
    Each packet is a minimal Ethernet / IPv4 / TCP frame.
    """
    import io, struct

    # pcap global header
    PCAP_MAGIC    = 0xA1B2C3D4
    PCAP_GLOBAL   = struct.pack("<IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, 65535, 1)

    def _build_syn_pkt(ip_id: int) -> bytes:
        # Ethernet header (14 bytes): dst mac, src mac, ethertype IPv4
        eth = b"\xff"*6 + b"\x00"*6 + b"\x08\x00"
        # IP header (20 bytes, no options)
        ip_ihl_ver  = (4 << 4) | 5
        ip_total    = 20 + 20   # IP + TCP, no payload
        ip_hdr = struct.pack(
            ">BBHHHBBH4s4s",
            ip_ihl_ver, 0, ip_total, ip_id, 0, 64, 6, 0,
            b"\xc0\xa8\x01\x01",  # src 192.168.1.1
            b"\xc0\xa8\x01\x02",  # dst 192.168.1.2
        )
        # Recompute IP checksum
        chk = 0
        for i in range(0, 20, 2):
            chk += (ip_hdr[i] << 8) + ip_hdr[i+1]
        while chk >> 16:
            chk = (chk & 0xFFFF) + (chk >> 16)
        chk = ~chk & 0xFFFF
        ip_hdr = ip_hdr[:10] + struct.pack(">H", chk) + ip_hdr[12:]

        # TCP header (20 bytes): SYN flag = 0x02
        src_port, dst_port = 12345, 80
        seq_num = 0xDEADBEEF
        ack_num = 0
        data_off = (5 << 4)   # 5 * 4 = 20 bytes
        flags = 0x02           # SYN only
        window = 65535
        tcp_hdr = struct.pack(
            ">HHIIBBHHH",
            src_port, dst_port, seq_num, ack_num,
            data_off, flags, window, 0, 0,
        )
        # TCP checksum
        pseudo = b"\xc0\xa8\x01\x01" + b"\xc0\xa8\x01\x02" + b"\x00\x06" + struct.pack(">H", 20)
        raw_tcp = tcp_hdr
        data_for_chk  = pseudo + raw_tcp
        if len(data_for_chk) % 2:
            data_for_chk += b"\x00"
        chk = 0
        for i in range(0, len(data_for_chk), 2):
            chk += (data_for_chk[i] << 8) + data_for_chk[i+1]
        while chk >> 16:
            chk = (chk & 0xFFFF) + (chk >> 16)
        chk = ~chk & 0xFFFF
        tcp_hdr = tcp_hdr[:16] + struct.pack(">H", chk) + tcp_hdr[18:]

        pkt = eth + ip_hdr + tcp_hdr
        return pkt

    buf = io.BytesIO()
    buf.write(PCAP_GLOBAL)
    PKT_HDR_FMT = "<IIII"
    for i in range(n_syns):
        pkt = _build_syn_pkt(i)
        buf.write(struct.pack(PKT_HDR_FMT, 0, i * 1000, len(pkt), len(pkt)))
        buf.write(pkt)
    return buf.getvalue()


def _make_h264_annexb_stub() -> bytes:
    """
    Build a minimal H.264 Annex B bitstream with one SPS NAL unit.
    SPS NAL type = 7, followed by two bytes of fake SPS data.
    """
    sps_payload = bytes([0x67, 0x42, 0x80])  # NAL header (type=7) + 2 fake SPS bytes
    return b"\x00\x00\x00\x01" + sps_payload + b"\x00\x00\x01" + bytes([0x68, 0xCE, 0x38, 0x80])


# ===========================================================================
# 1. Network Steganography — TCP ISN
# ===========================================================================

class TestTcpIsn:
    """Tests for stegavault.methods.network.tcp_isn"""

    def setup_method(self) -> None:
        from stegavault.methods.network.tcp_isn import TcpIsnMethod
        from stegavault.core.models import EmbedMethod
        self.method = TcpIsnMethod()
        assert self.method.method_id == EmbedMethod.TCP_ISN

    def test_registration(self) -> None:
        from stegavault.methods.registry import _REGISTRY
        from stegavault.core.models import EmbedMethod
        from stegavault.methods.registry import _auto_discover
        _auto_discover()
        assert EmbedMethod.TCP_ISN in _REGISTRY

    def test_capacity_non_zero(self) -> None:
        from stegavault.core.models import SecurityLevel
        pcap = _make_pcap_with_syn_packets(20)
        img = np.frombuffer(pcap, dtype=np.uint8)
        cap = self.method.capacity(img, SecurityLevel.MEDIUM)
        assert cap.max_bits > 0
        assert cap.safe_bits > 0
        assert cap.max_bits >= cap.safe_bits

    def test_round_trip(self) -> None:
        from stegavault.core.models import EmbedConfig, EmbedMethod, SecurityLevel
        from stegavault.utils.crypto import bytes_to_bits, bits_to_bytes

        pcap = _make_pcap_with_syn_packets(50)
        img  = np.frombuffer(pcap, dtype=np.uint8)
        payload = b"Hello TCP ISN"

        payload_bits = bytes_to_bits(payload)
        config = EmbedConfig(
            carrier_path=Path("dummy.pcap"),
            payload=payload,
            method=EmbedMethod.TCP_ISN,
            password="test_password",
            security_level=SecurityLevel.MEDIUM,
        )
        stego = self.method.embed(img, payload_bits, config)
        extracted_bits = self.method.extract(stego, config)
        extracted = bits_to_bytes(extracted_bits[:len(payload_bits)])
        assert extracted == payload

    def test_password_changes_embedding(self) -> None:
        from stegavault.core.models import EmbedConfig, EmbedMethod, SecurityLevel
        from stegavault.utils.crypto import bytes_to_bits

        pcap = _make_pcap_with_syn_packets(30)
        img  = np.frombuffer(pcap, dtype=np.uint8)
        bits = bytes_to_bits(b"Secret")

        def _embed(pw: str) -> np.ndarray:
            cfg = EmbedConfig(
                carrier_path=Path("d.pcap"), payload=b"Secret",
                method=EmbedMethod.TCP_ISN, password=pw,
                security_level=SecurityLevel.LOW,
            )
            return self.method.embed(img, bits, cfg)

        stego1 = _embed("pw1")
        stego2 = _embed("pw2")
        assert not np.array_equal(stego1, stego2), "Different passwords should produce different stego"

    def test_supported_carriers(self) -> None:
        assert "pcap" in self.method.supported_carriers


# ===========================================================================
# 2. HILL + STC — Syndrome-Trellis Coding
# ===========================================================================

class TestHillSTC:
    """Tests for stegavault.methods.spatial.hill_stc"""

    def setup_method(self) -> None:
        from stegavault.methods.spatial.hill_stc import HILLSTCMethod
        from stegavault.core.models import EmbedMethod
        self.method = HILLSTCMethod()
        assert self.method.method_id == EmbedMethod.HILL_STC

    def test_registration(self) -> None:
        from stegavault.methods.registry import _REGISTRY, _auto_discover
        from stegavault.core.models import EmbedMethod
        _auto_discover()
        assert EmbedMethod.HILL_STC in _REGISTRY

    def test_capacity_medium(self) -> None:
        from stegavault.core.models import SecurityLevel
        img = _rgb_image(64, 64)
        cap = self.method.capacity(img, SecurityLevel.MEDIUM)
        assert cap.safe_bits > 0
        assert cap.psnr_estimate_db > 40.0
        assert cap.ssim_estimate > 0.99

    def test_embed_modifies_image(self) -> None:
        from stegavault.core.models import EmbedConfig, EmbedMethod, SecurityLevel
        img = _rgb_image(64, 64)
        bits = [0, 1] * 100
        cfg = EmbedConfig(
            carrier_path=Path("c.png"), payload=b"",
            method=EmbedMethod.HILL_STC, password="pw",
            security_level=SecurityLevel.MEDIUM,
        )
        stego = self.method.embed(img, bits, cfg)
        assert stego.shape == img.shape
        assert not np.array_equal(stego, img)

    def test_round_trip_small(self) -> None:
        from stegavault.core.models import EmbedConfig, EmbedMethod, SecurityLevel
        from stegavault.utils.crypto import bytes_to_bits, bits_to_bytes

        img     = _rgb_image(64, 64)
        payload = b"STC test"
        bits    = bytes_to_bits(payload)
        cfg     = EmbedConfig(
            carrier_path=Path("c.png"), payload=payload,
            method=EmbedMethod.HILL_STC, password="my_key",
            security_level=SecurityLevel.MEDIUM,
        )
        stego  = self.method.embed(img, bits, cfg)
        ex_bits = self.method.extract(stego, cfg)
        recovered = bits_to_bytes(ex_bits[:len(bits)])
        assert recovered == payload

    def test_psnr_above_threshold(self) -> None:
        from stegavault.core.models import EmbedConfig, EmbedMethod, SecurityLevel
        from stegavault.utils.image_io import compute_psnr

        img  = _rgb_image(64, 64)
        bits = [1, 0] * 200
        cfg  = EmbedConfig(
            carrier_path=Path("c.png"), payload=b"",
            method=EmbedMethod.HILL_STC, password="k",
            security_level=SecurityLevel.MEDIUM,
        )
        stego = self.method.embed(img, bits, cfg)
        psnr  = compute_psnr(img, stego)
        assert psnr >= 35.0, f"PSNR {psnr:.2f} dB is too low"

    def test_security_levels_differ_in_capacity(self) -> None:
        from stegavault.core.models import SecurityLevel
        img = _rgb_image(64, 64)
        cap_low  = self.method.capacity(img, SecurityLevel.LOW)
        cap_med  = self.method.capacity(img, SecurityLevel.MEDIUM)
        cap_high = self.method.capacity(img, SecurityLevel.HIGH)
        assert cap_low.safe_bits > cap_med.safe_bits > cap_high.safe_bits


# ===========================================================================
# 3. Rust Zero-Copy API Shim
# ===========================================================================

class TestRustZeroCopy:
    """Verify that Rust extensions accept numpy arrays (zero-copy API)."""

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("stegavault_rust"),
        reason="stegavault_rust not compiled",
    )
    def test_hill_cost_map_accepts_2d_array(self) -> None:
        from stegavault_rust import hill_cost_map
        gray = np.random.rand(64, 64).astype(np.float64)
        result = hill_cost_map(gray)
        result_arr = np.asarray(result)
        assert result_arr.shape == (64, 64)
        assert result_arr.min() >= 0.0
        assert result_arr.max() <= 1.0

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("stegavault_rust"),
        reason="stegavault_rust not compiled",
    )
    def test_dct_block_energy_accepts_2d_array(self) -> None:
        from stegavault_rust import dct_block_energy
        gray = np.random.rand(64, 64).astype(np.float64)
        result = dct_block_energy(gray)
        result_arr = np.asarray(result)
        assert result_arr.shape == (64,)  # 64//8 * 64//8 = 64 blocks

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("stegavault_rust"),
        reason="stegavault_rust not compiled",
    )
    def test_spam_features_accepts_2d_array(self) -> None:
        from stegavault_rust import spam_features_rust
        gray = np.random.randint(0, 256, (64, 64), dtype=np.int32)
        result = spam_features_rust(gray, 3)
        result_arr = np.asarray(result)
        assert result_arr.ndim == 1
        assert result_arr.sum() > 0

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("stegavault_rust"),
        reason="stegavault_rust not compiled",
    )
    def test_adaptive_lsb_embed_accepts_numpy(self) -> None:
        from stegavault_rust import adaptive_lsb_embed
        stego     = np.zeros(64 * 64 * 3, dtype=np.uint8)
        bits      = np.array([1, 0, 1, 1], dtype=np.uint8)
        depth_map = np.ones(64 * 64, dtype=np.uint8)
        out, n_embedded = adaptive_lsb_embed(stego, bits, depth_map, 64, 64, 3)
        out_arr = np.asarray(out)
        assert out_arr.shape == stego.shape
        assert n_embedded == len(bits)

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("stegavault_rust"),
        reason="stegavault_rust not compiled",
    )
    def test_stc_viterbi_embed_available(self) -> None:
        from stegavault_rust import stc_viterbi_embed
        cover   = np.zeros(100, dtype=np.uint8)
        payload = np.array([1, 0, 1, 0, 1], dtype=np.uint8)
        costs   = np.ones(100, dtype=np.float64) * 0.1
        stego   = stc_viterbi_embed(cover, payload, costs)
        assert np.asarray(stego).shape == (100,)


# ===========================================================================
# 4. YeNet CNN Steganalysis Detector
# ===========================================================================

class TestYeNetDetector:
    """Tests for stegavault.analysis.cnn_detector.YeNetDetector"""

    def test_import(self) -> None:
        from stegavault.analysis.cnn_detector import YeNetDetector
        yn = YeNetDetector()
        assert yn.mode in ("neural", "heuristic")

    def test_detect_clean_image(self) -> None:
        from stegavault.analysis.cnn_detector import YeNetDetector
        img = _rgb_image(64, 64, seed=1)
        yn  = YeNetDetector()
        result = yn.detect(img)
        assert "score" in result
        assert "triggered" in result
        assert "features" in result
        assert 0.0 <= result["score"] <= 1.0
        assert result["features"].shape == (150,)

    def test_detect_stego_image_has_higher_score(self) -> None:
        """A heavily modified image should score higher than the clean cover."""
        from stegavault.analysis.cnn_detector import YeNetDetector
        from stegavault.methods.registry import _auto_discover

        _auto_discover()
        # Use a more structured 'clean' image (smooth gradient)
        h, w = 128, 128
        y, x = np.mgrid[0:h, 0:w]
        img = ((x / w * 255 + y / h * 255) / 2).astype(np.uint8)
        img = np.stack([img, img, img], axis=-1)
        
        # Inject heavy LSB noise to simulate stego
        rng   = np.random.default_rng(0)
        noisy = img.copy()
        noisy = (noisy & 0xFE) | rng.integers(0, 2, noisy.shape, dtype=np.uint8)

        yn    = YeNetDetector()
        clean_score = yn.detect(img)["score"]
        stego_score = yn.detect(noisy)["score"]
        assert stego_score >= clean_score, (
            f"Expected stego score ({stego_score:.4f}) >= clean score ({clean_score:.4f})"
        )

    def test_gradcam_output(self, tmp_path: Path) -> None:
        from stegavault.analysis.cnn_detector import YeNetDetector
        img    = _rgb_image(64, 64)
        heatmap_path = tmp_path / "heatmap.png"
        yn     = YeNetDetector()
        result = yn.detect(img, gradcam_output_path=heatmap_path)
        assert heatmap_path.exists(), "Grad-CAM heatmap was not created"

    def test_integrated_in_steganalyser(self) -> None:
        from stegavault.analysis import StegAnalyser
        analyser = StegAnalyser()
        img      = _rgb_image(32, 32)
        bundle   = analyser.analyse(img, Path("test.png"))
        detector_names = [r.detector for r in bundle.results]
        assert "yenet_cnn" in detector_names, "YeNet CNN detector not found in analysis bundle"

    def test_save_and_load_weights(self, tmp_path: Path) -> None:
        from stegavault.analysis.cnn_detector import YeNetDetector
        yn     = YeNetDetector(weights_path=tmp_path / "w.npz")
        W = np.random.randn(150)
        b = np.float64(0.1)
        yn.save_weights(W, b, tmp_path / "w.npz")
        yn2 = YeNetDetector(weights_path=tmp_path / "w.npz")
        assert yn2.mode == "neural"


# ===========================================================================
# 5. H.264 NAL SEI Steganography
# ===========================================================================

class TestH264Nal:
    """Tests for stegavault.methods.video.h264_nal"""

    def setup_method(self) -> None:
        from stegavault.methods.video.h264_nal import H264NalMethod
        from stegavault.core.models import EmbedMethod
        self.method = H264NalMethod()
        assert self.method.method_id == EmbedMethod.H264_NAL

    def test_registration(self) -> None:
        from stegavault.methods.registry import _REGISTRY, _auto_discover
        from stegavault.core.models import EmbedMethod
        _auto_discover()
        assert EmbedMethod.H264_NAL in _REGISTRY

    def test_capacity_with_sps(self) -> None:
        from stegavault.core.models import SecurityLevel
        h264 = _make_h264_annexb_stub()
        img  = np.frombuffer(h264, dtype=np.uint8)
        cap  = self.method.capacity(img, SecurityLevel.MEDIUM)
        assert cap.max_bits > 0
        assert cap.psnr_estimate_db == float("inf")   # zero pixel modification
        assert cap.ssim_estimate == 1.0

    def test_round_trip(self) -> None:
        from stegavault.core.models import EmbedConfig, EmbedMethod, SecurityLevel
        from stegavault.utils.crypto import bytes_to_bits, bits_to_bytes

        h264    = _make_h264_annexb_stub()
        img     = np.frombuffer(h264, dtype=np.uint8)
        payload = b"H264 SEI secret"
        bits    = bytes_to_bits(payload)

        cfg = EmbedConfig(
            carrier_path=Path("video.264"), payload=payload,
            method=EmbedMethod.H264_NAL, password="pw",
            security_level=SecurityLevel.MEDIUM,
        )
        stego     = self.method.embed(img, bits, cfg)
        ex_bits   = self.method.extract(stego, cfg)
        recovered = bits_to_bytes(ex_bits[:len(bits)])
        assert recovered == payload

    def test_stego_is_valid_h264(self) -> None:
        """Stego output should still contain valid H.264 start codes."""
        from stegavault.core.models import EmbedConfig, EmbedMethod, SecurityLevel
        from stegavault.utils.crypto import bytes_to_bits

        h264 = _make_h264_annexb_stub()
        img  = np.frombuffer(h264, dtype=np.uint8)
        bits = bytes_to_bits(b"test")
        cfg  = EmbedConfig(
            carrier_path=Path("v.264"), payload=b"test",
            method=EmbedMethod.H264_NAL, password="k",
            security_level=SecurityLevel.MEDIUM,
        )
        stego      = self.method.embed(img, bits, cfg)
        stego_bytes = bytes(stego.tobytes())
        # Must contain at least one H.264 start code
        assert b"\x00\x00\x00\x01" in stego_bytes or b"\x00\x00\x01" in stego_bytes

    def test_extract_returns_empty_on_clean(self) -> None:
        """Extracting from a stream with no StegaVault SEI should return empty."""
        h264 = _make_h264_annexb_stub()
        img  = np.frombuffer(h264, dtype=np.uint8)
        from stegavault.core.models import EmbedConfig, EmbedMethod, SecurityLevel
        cfg  = EmbedConfig(
            carrier_path=Path("v.264"), payload=b"",
            method=EmbedMethod.H264_NAL, password="k",
            security_level=SecurityLevel.MEDIUM,
        )
        bits = self.method.extract(img, cfg)
        assert bits == []

    def test_large_payload_round_trip(self) -> None:
        """Test with a payload near 4 KB."""
        from stegavault.core.models import EmbedConfig, EmbedMethod, SecurityLevel
        from stegavault.utils.crypto import bytes_to_bits, bits_to_bytes

        h264    = _make_h264_annexb_stub()
        img     = np.frombuffer(h264, dtype=np.uint8)
        payload = b"X" * 1024   # 1 KB
        bits    = bytes_to_bits(payload)
        cfg     = EmbedConfig(
            carrier_path=Path("v.264"), payload=payload,
            method=EmbedMethod.H264_NAL, password="pw",
            security_level=SecurityLevel.LOW,
        )
        stego     = self.method.embed(img, bits, cfg)
        ex_bits   = self.method.extract(stego, cfg)
        recovered = bits_to_bytes(ex_bits[:len(bits)])
        assert recovered == payload


# ===========================================================================
# 6. WASM / Pyodide Bridge
# ===========================================================================

class TestWasmBridge:
    """Tests for stegavault.wasm.bridge.WasmBridge"""

    def setup_method(self) -> None:
        from stegavault.wasm.bridge import WasmBridge
        self.bridge = WasmBridge()

    def test_ping(self) -> None:
        resp = json.loads(self.bridge.handle_json('{"action": "ping"}'))
        assert resp["status"] == "ok"
        assert "python_version" in resp

    def test_methods(self) -> None:
        resp = json.loads(self.bridge.handle_json('{"action": "methods"}'))
        assert isinstance(resp, list)
        assert len(resp) >= 16   # at least 16 methods registered
        method_ids = [m["id"] for m in resp]
        assert "adaptive_lsb" in method_ids
        assert "video_lsb" in method_ids
        assert "hill_stc" in method_ids
        assert "tcp_isn" in method_ids

    def test_capacity(self) -> None:
        img = _rgb_image(64, 64)
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        carrier_b64 = base64.b64encode(buf.getvalue()).decode()
        req = json.dumps({
            "action": "capacity",
            "carrier_b64": carrier_b64,
            "method": "adaptive_lsb",
            "level": "medium",
        })
        resp = json.loads(self.bridge.handle_json(req))
        assert "safe_bytes" in resp
        assert resp["safe_bytes"] > 0

    def test_embed_extract_round_trip(self) -> None:
        img = _rgb_image(128, 128)
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        carrier_b64 = base64.b64encode(buf.getvalue()).decode()
        payload     = b"Pyodide test payload"
        payload_b64 = base64.b64encode(payload).decode()

        # Embed
        embed_req = json.dumps({
            "action": "embed",
            "carrier_b64": carrier_b64,
            "payload_b64": payload_b64,
            "method": "adaptive_lsb",
            "password": "bridge_test",
            "level": "medium",
        })
        embed_resp = json.loads(self.bridge.handle_json(embed_req))
        assert "stego_b64" in embed_resp
        assert embed_resp["psnr_db"] > 20.0

        # Extract
        extract_req = json.dumps({
            "action": "extract",
            "stego_b64": embed_resp["stego_b64"],
            "method": "adaptive_lsb",
            "password": "bridge_test",
            "level": "medium",
        })
        extract_resp = json.loads(self.bridge.handle_json(extract_req))
        assert "payload_b64" in extract_resp
        recovered = base64.b64decode(extract_resp["payload_b64"])
        assert recovered == payload

    def test_unknown_action(self) -> None:
        resp = json.loads(self.bridge.handle_json('{"action": "invalid"}'))
        assert "error" in resp

    def test_invalid_json(self) -> None:
        resp = json.loads(self.bridge.handle_json("not json"))
        assert "error" in resp

    def test_wrong_password_fails(self) -> None:
        img = _rgb_image(128, 128)
        from PIL import Image
        from stegavault.core.exceptions import ExtractionError

        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        carrier_b64 = base64.b64encode(buf.getvalue()).decode()
        payload_b64 = base64.b64encode(b"secret").decode()

        embed_req = json.dumps({
            "action": "embed",
            "carrier_b64": carrier_b64,
            "payload_b64": payload_b64,
            "method": "adaptive_lsb",
            "password": "correct_pw",
            "level": "medium",
        })
        embed_resp = json.loads(self.bridge.handle_json(embed_req))

        extract_req = json.dumps({
            "action": "extract",
            "stego_b64": embed_resp["stego_b64"],
            "method": "adaptive_lsb",
            "password": "wrong_pw",    # intentionally wrong
            "level": "medium",
        })
        extract_resp = json.loads(self.bridge.handle_json(extract_req))
        assert "error" in extract_resp


# ===========================================================================
# Integration: Full Phase 8 pipeline via StegaCore
# ===========================================================================

class TestPhase8Integration:
    """End-to-end tests through the StegaCore engine for all Phase 8 methods."""

    @pytest.mark.parametrize("method_id", ["hill_stc"])
    def test_stegacore_embed_extract(self, method_id: str) -> None:
        from stegavault.core.engine import StegaCore
        core    = StegaCore()
        img     = _rgb_image(64, 64)
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        carrier_bytes = buf.getvalue()

        result = core.embed(carrier_bytes, b"integration", method=method_id, password="pw")
        assert result.stego_bytes
        recovered = core.extract(result.stego_bytes, method=method_id, password="pw")
        assert recovered.payload == b"integration"

    def test_h264_nal_via_engine(self) -> None:
        from stegavault.core.engine import StegaCore
        core         = StegaCore()
        h264_bytes   = _make_h264_annexb_stub()
        result       = core.embed(h264_bytes, b"NAL test", method="h264_nal", password="pw")
        assert result.stego_bytes
        recovered    = core.extract(result.stego_bytes, method="h264_nal", password="pw")
        assert recovered.payload == b"NAL test"
