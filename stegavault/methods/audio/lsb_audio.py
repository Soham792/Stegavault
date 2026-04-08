"""
stegavault.methods.audio.lsb_audio
------------------------------------
Audio Steganography: LSB Substitution + Phase Coding.

Two complementary methods in one module:

Method A — LSB Audio
---------------------
Replace the least-significant bit of each 16-bit PCM audio sample.
Works on WAV/FLAC files. Inaudible for 16-bit audio because the
quantisation noise is already ~96 dB below the signal.

Capacity: n_samples bits (one bit per sample).
Weakness: susceptible to sample-pair analysis (SPA) steganalysis.

Method B — Phase Coding
------------------------
Modifies the initial phase of audio segments to encode message bits,
exploiting the human auditory system's insensitivity to absolute phase.

Algorithm:
1. Divide audio into N non-overlapping segments of length L samples.
   L = 1024 (power of 2 for FFT efficiency).
2. Apply FFT to each segment.
3. Compute the inter-segment phase differences (these encode the
   original signal's phase continuity — preserve these).
4. For the FIRST segment only, replace the phase at each frequency bin
   with either 0 (bit=0) or π/2 (bit=1).
   The number of bits per segment = n_frequency_bins used.
5. Propagate: adjust subsequent segments to maintain phase differences.
6. Apply inverse FFT and reconstruct.

Security: Phase modifications are imperceptible because human hearing
is insensitive to the absolute phase of individual frequency components
(only sensitive to relative phase = inter-segment differences preserved).

References
----------
* Bender, W., Gruhl, D., Morimoto, N., Lu, A. (1996).  Techniques for
  data hiding.  IBM Systems Journal, 35(3-4), 313–336.  (Phase coding)
* Petitcolas, F.A.P. et al. (2001).  Information hiding — A survey.
  Proc. IEEE, 87(7), 1062–1078.
"""

from __future__ import annotations

import hashlib
import io
import struct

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

# Phase coding segment length (must be power of 2)
_SEGMENT_LEN   = 1024
# Frequency bins used per segment for phase coding (use first half, skip DC)
_BINS_PER_SEG  = _SEGMENT_LEN // 4   # conservative: lower 25% of spectrum

# LSB capacity fractions
_LSB_CAPACITY_FRACTIONS: dict[SecurityLevel, float] = {
    SecurityLevel.LOW:    0.50,
    SecurityLevel.MEDIUM: 0.25,
    SecurityLevel.HIGH:   0.10,
}


def _load_wav_samples(path_or_bytes: bytes) -> tuple[NDArray[np.int16], int, int]:
    """
    Parse a minimal WAV file and return (samples, sample_rate, n_channels).
    Returns mono samples (first channel if stereo).
    """
    buf = io.BytesIO(path_or_bytes)
    # RIFF header
    riff, size, wave = struct.unpack("<4sI4s", buf.read(12))
    if riff != b"RIFF" or wave != b"WAVE":
        raise ValueError("Not a valid WAV file.")
    # Chunk scan
    sample_rate = 44100
    n_channels  = 1
    data_bytes  = b""
    while True:
        hdr = buf.read(8)
        if len(hdr) < 8:
            break
        chunk_id, chunk_size = struct.unpack("<4sI", hdr)
        chunk_data = buf.read(chunk_size)
        if chunk_id == b"fmt ":
            _audio_fmt, n_channels, sample_rate = struct.unpack("<HHI", chunk_data[:8])
        elif chunk_id == b"data":
            data_bytes = chunk_data
            break
    samples = np.frombuffer(data_bytes, dtype=np.int16).copy()
    if n_channels > 1:
        samples = samples[::n_channels]   # take first channel
    return samples, sample_rate, n_channels


def _save_wav_samples(
    samples: NDArray[np.int16],
    sample_rate: int,
    n_channels: int = 1,
) -> bytes:
    """Encode samples as a minimal PCM WAV file and return bytes."""
    buf = io.BytesIO()
    n_samples = len(samples)
    data_bytes = samples.tobytes()
    data_size  = len(data_bytes)
    fmt_size   = 16
    riff_size  = 4 + (8 + fmt_size) + (8 + data_size)
    buf.write(struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE"))
    buf.write(struct.pack("<4sI", b"fmt ", fmt_size))
    buf.write(struct.pack("<HHIIHH", 1, n_channels, sample_rate,
                          sample_rate * n_channels * 2, n_channels * 2, 16))
    buf.write(struct.pack("<4sI", b"data", data_size))
    buf.write(data_bytes)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# LSB Audio method
# ---------------------------------------------------------------------------

@register_method
class LSBAudioMethod(BaseMethod):
    """LSB substitution on 16-bit PCM audio samples."""

    method_id    = EmbedMethod.LSB_AUDIO
    display_name = "LSB Audio (PCM)"
    description  = (
        "Replaces the LSB of each 16-bit PCM sample in WAV/FLAC files. "
        "Inaudible at 16-bit depth (quantisation noise ≈ -96 dB). "
        "Password-seeded PRNG selects which samples to modify."
    )
    supported_carriers = frozenset({"wav"})

    def _get_sample_indices(
        self,
        n_samples: int,
        n_bits: int,
        password: str,
    ) -> list[int]:
        """Password-seeded selection of sample indices."""
        seed = int(hashlib.sha256(f"lsb_audio:{password}:{n_samples}".encode()).hexdigest(), 16) % 2**32
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_samples)
        return perm[:n_bits].tolist()

    def capacity(
        self,
        image: NDArray[np.uint8],
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
    ) -> CapacityReport:
        # Parse the WAV to get actual sample count (most accurate)
        try:
            samples, _, _ = _load_wav_samples(image.tobytes())
            n_samples = len(samples)
        except Exception:
            n_samples = len(image.reshape(-1)) // 2   # fallback: 2 bytes per int16
        frac = _LSB_CAPACITY_FRACTIONS[security_level]
        safe_bits = int(n_samples * frac)
        max_bits  = int(n_samples * _LSB_CAPACITY_FRACTIONS[SecurityLevel.LOW])
        return CapacityReport(
            method=self.method_id,
            max_bits=max_bits,
            safe_bits=safe_bits,
            security_level=security_level,
            psnr_estimate_db=96.0,    # 16-bit audio dynamic range
            ssim_estimate=1.0,
            notes=["16-bit PCM WAV. Inaudible — 1-LSB change is -96 dB SNR."],
        )

    @staticmethod
    def _to_bytes(image: NDArray[np.uint8]) -> bytes:
        """Convert uint8 ndarray to bytes, regardless of dtype."""
        return image.tobytes()

    def embed(
        self,
        image: NDArray[np.uint8],
        payload_bits: list[int],
        config: EmbedConfig,
    ) -> NDArray[np.uint8]:
        raw = self._to_bytes(image)
        try:
            samples, sr, nch = _load_wav_samples(raw)
        except Exception:
            samples = np.frombuffer(raw, dtype=np.int16).copy()
            sr, nch = 44100, 1

        cap = self.capacity(image, config.security_level)
        self._validate_capacity(payload_bits, cap)

        indices = self._get_sample_indices(len(samples), len(payload_bits), config.password)
        for bit, idx in zip(payload_bits, indices):
            s = int(samples[idx])
            samples[idx] = np.int16((s & ~1) | bit)

        wav_bytes = _save_wav_samples(samples, sr, nch)
        return np.frombuffer(wav_bytes, dtype=np.uint8).copy()

    def extract(
        self,
        image: NDArray[np.uint8],
        config: EmbedConfig,
    ) -> list[int]:
        raw = self._to_bytes(image)
        try:
            samples, _, _ = _load_wav_samples(raw)
        except Exception:
            samples = np.frombuffer(raw, dtype=np.int16)

        cap = self.capacity(image, config.security_level)
        indices = self._get_sample_indices(len(samples), cap.safe_bits, config.password)
        return [int(samples[i]) & 1 for i in indices]


# ---------------------------------------------------------------------------
# Phase Coding method
# ---------------------------------------------------------------------------

@register_method
class PhaseCodingMethod(BaseMethod):
    """
    Phase coding audio steganography.
    Encodes bits in the phase of FFT frequency bins — inaudible because
    human hearing is insensitive to absolute phase.
    """

    method_id    = EmbedMethod.PHASE_CODING
    display_name = "Phase Coding (FFT)"
    description  = (
        "Encodes bits in the initial phase of FFT frequency bins. "
        "Adjusts subsequent segments to preserve inter-segment phase "
        "differences (perceptually transparent). Works on WAV files."
    )
    supported_carriers = frozenset({"wav"})

    def capacity(
        self,
        image: NDArray[np.uint8],
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
    ) -> CapacityReport:
        raw = image.tobytes()
        try:
            samples, _, _ = _load_wav_samples(raw)
        except Exception:
            samples = np.frombuffer(raw, dtype=np.int16).copy()

        n_segments = len(samples) // _SEGMENT_LEN
        bins_per_seg = {
            SecurityLevel.LOW:    _BINS_PER_SEG,
            SecurityLevel.MEDIUM: _BINS_PER_SEG // 2,
            SecurityLevel.HIGH:   _BINS_PER_SEG // 4,
        }[security_level]
        safe_bits = n_segments * bins_per_seg
        max_bits  = n_segments * _BINS_PER_SEG

        return CapacityReport(
            method=self.method_id,
            max_bits=max_bits,
            safe_bits=safe_bits,
            security_level=security_level,
            psnr_estimate_db=80.0,
            ssim_estimate=1.0,
            notes=[
                f"Segment length: {_SEGMENT_LEN} samples.",
                f"Bins per segment at {security_level.name}: {bins_per_seg}.",
                "Inter-segment phase differences preserved for imperceptibility.",
            ],
        )

    def embed(
        self,
        image: NDArray[np.uint8],
        payload_bits: list[int],
        config: EmbedConfig,
    ) -> NDArray[np.uint8]:
        raw = bytes(image.tobytes())
        try:
            samples, sr, nch = _load_wav_samples(raw)
        except Exception:
            samples = np.frombuffer(raw, dtype=np.int16).copy()
            sr, nch = 44100, 1

        cap = self.capacity(image, config.security_level)
        self._validate_capacity(payload_bits, cap)

        bins_per_seg = {
            SecurityLevel.LOW:    _BINS_PER_SEG,
            SecurityLevel.MEDIUM: _BINS_PER_SEG // 2,
            SecurityLevel.HIGH:   _BINS_PER_SEG // 4,
        }[config.security_level]

        samples_f = samples.astype(np.float64)
        n_segments = len(samples_f) // _SEGMENT_LEN
        bit_idx = 0

        # Compute FFT for all segments
        segments = [
            np.fft.fft(samples_f[i * _SEGMENT_LEN:(i + 1) * _SEGMENT_LEN])
            for i in range(n_segments)
        ]

        # Compute inter-segment phase differences (to preserve)
        phases = [np.angle(seg) for seg in segments]
        magnitudes = [np.abs(seg) for seg in segments]
        phase_diffs = [phases[i + 1] - phases[i] for i in range(n_segments - 1)]

        # Encode bits into first segment's phase
        new_phases = [phases[0].copy()]
        for i in range(n_segments):
            if bit_idx >= len(payload_bits):
                break
            for b in range(1, bins_per_seg + 1):   # skip DC bin 0
                if bit_idx >= len(payload_bits):
                    break
                bit = payload_bits[bit_idx]
                new_phase = 0.0 if bit == 0 else np.pi / 2
                new_phases[0][b] = new_phase
                # Mirror for real signal symmetry
                new_phases[0][-b] = -new_phase
                bit_idx += 1

        # Propagate: subsequent segments maintain phase diffs
        for i in range(1, n_segments):
            prev_phase = new_phases[i - 1]
            new_phase_i = prev_phase + phase_diffs[i - 1]
            new_phases.append(new_phase_i)

        # Reconstruct from modified phases + original magnitudes
        result = samples_f.copy()
        for i in range(n_segments):
            seg_fft = magnitudes[i] * np.exp(1j * new_phases[i])
            reconstructed = np.fft.ifft(seg_fft).real
            result[i * _SEGMENT_LEN:(i + 1) * _SEGMENT_LEN] = reconstructed

        out_samples = np.clip(result, -32768, 32767).astype(np.int16)
        wav_bytes = _save_wav_samples(out_samples, sr, nch)
        return np.frombuffer(wav_bytes, dtype=np.uint8).copy()

    def extract(
        self,
        image: NDArray[np.uint8],
        config: EmbedConfig,
    ) -> list[int]:
        raw = bytes(image.tobytes())
        try:
            samples, _, _ = _load_wav_samples(raw)
        except Exception:
            samples = np.frombuffer(raw, dtype=np.int16).copy()

        bins_per_seg = {
            SecurityLevel.LOW:    _BINS_PER_SEG,
            SecurityLevel.MEDIUM: _BINS_PER_SEG // 2,
            SecurityLevel.HIGH:   _BINS_PER_SEG // 4,
        }[config.security_level]

        samples_f = samples.astype(np.float64)
        n_segments = len(samples_f) // _SEGMENT_LEN
        bits: list[int] = []

        # Read from first segment phase
        first_seg_fft = np.fft.fft(samples_f[:_SEGMENT_LEN])
        first_phase = np.angle(first_seg_fft)

        for b in range(1, bins_per_seg + 1):
            phase = first_phase[b]
            # Decode: phase near 0 → bit 0, phase near π/2 → bit 1
            bits.append(0 if abs(phase) < np.pi / 4 else 1)

        # Additional segments
        for i in range(1, n_segments):
            seg_fft = np.fft.fft(samples_f[i * _SEGMENT_LEN:(i + 1) * _SEGMENT_LEN])
            prev_fft = np.fft.fft(samples_f[(i - 1) * _SEGMENT_LEN:i * _SEGMENT_LEN])
            # Recover original first-segment phase via phase diff reversal
            # (simplified: just read each segment directly for this impl)
            phase = np.angle(seg_fft)
            for b in range(1, bins_per_seg + 1):
                bits.append(0 if abs(phase[b]) < np.pi / 4 else 1)

        return bits
