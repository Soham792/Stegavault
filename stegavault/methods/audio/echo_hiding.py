"""
stegavault.methods.audio.echo_hiding
--------------------------------------
Echo Hiding Audio Steganography.

Background
----------
Echo hiding (Bender et al., 1996) embeds information by introducing a faint
echo into the host audio signal.  The echo is imperceptible because:
  1. Its amplitude is well below the just-noticeable difference (JND).
  2. Human hearing exhibits forward masking: a loud sound masks softer
     sounds that follow it within 20–100 ms.

The two echo delays ( d0 for bit=0, d1 for bit=1 ) are chosen so that
they differ enough to be reliably decoded, but both short enough to be
masked by the original signal.

Algorithm
---------
1. Divide the audio into non-overlapping segments of length L.
2. For each segment, decide which bit to embed (from payload_bits).
3. Add the scaled, delayed version of the segment to itself:
      y[n] = x[n] + α * x[n - d_bit]
   where α = echo_amplitude (default 0.25) and d_bit ∈ {d0, d1}.
4. Reconstruction: apply a cepstrum analysis to each received segment.
   The echo appears as a peak at either d0 or d1 in the real cepstrum.
   The decoder reads which delay has the larger peak → extracts the bit.

Parameters (tuned for 44100 Hz audio)
--------------------------------------
  echo_amplitude: 0.25   — 4× below original; masked by forward masking
  d0:             100     — delay for bit=0 (≈2.3 ms at 44100 Hz)
  d1:             150     — delay for bit=1 (≈3.4 ms at 44100 Hz)
  segment_len:    8192    — ≈186 ms per segment; one bit per segment

Capacity
--------
  capacity = n_segments bits = n_samples / 8192 bits
  ≈ 5.4 bits/second at 44100 Hz (one bit per 186 ms segment)

Security properties
-------------------
  * Echo is inaudible at amplitude ≤ 0.3 for broadband signals.
  * Susceptible to cepstrum analysis steganalysis.
  * Combined with password-seeded segment permutation for basic security.

References
----------
* Bender, W., Gruhl, D., Morimoto, N., & Lu, A. (1996). Techniques for
  data hiding. IBM Systems Journal, 35(3-4), 313–336.
* Oh, H.O., Seok, J.W., Hong, J.W., & Youn, D.H. (2001). New echo embedding
  technique for robust and imperceptible audio watermarking.
  Proc. IEEE ICASSP 2001.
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

# ---------------------------------------------------------------------------
# Echo parameters (tuned for 44100 Hz PCM)
# ---------------------------------------------------------------------------

_ECHO_AMPLITUDE = 0.25        # Echo amplitude (fraction of original signal)
_ECHO_D0 = 100                # Delay samples for bit=0
_ECHO_D1 = 150                # Delay samples for bit=1
_SEGMENT_LEN = 8192           # Samples per segment (one bit per segment)

_CAPACITY_FRACTIONS: dict[SecurityLevel, float] = {
    SecurityLevel.LOW:    0.90,
    SecurityLevel.MEDIUM: 0.60,
    SecurityLevel.HIGH:   0.35,
}


# ---------------------------------------------------------------------------
# WAV helpers (re-used from lsb_audio)
# ---------------------------------------------------------------------------

def _load_wav_samples(raw: bytes) -> tuple[NDArray[np.float64], int, int]:
    """Parse WAV bytes → (float64 samples in [-1, 1], sample_rate, n_channels)."""
    buf = io.BytesIO(raw)
    riff, _size, wave = struct.unpack("<4sI4s", buf.read(12))
    if riff != b"RIFF" or wave != b"WAVE":
        raise ValueError("Not a valid WAV file.")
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
            _fmt, n_channels, sample_rate = struct.unpack("<HHI", chunk_data[:8])
        elif chunk_id == b"data":
            data_bytes = chunk_data
            break
    samples_i16 = np.frombuffer(data_bytes, dtype=np.int16).copy()
    if n_channels > 1:
        samples_i16 = samples_i16[::n_channels]
    return samples_i16.astype(np.float64) / 32768.0, sample_rate, n_channels


def _save_wav_samples(
    samples_f64: NDArray[np.float64], sample_rate: int, n_channels: int = 1
) -> bytes:
    """Encode float64 samples → WAV bytes (16-bit PCM)."""
    samples_i16 = np.clip(
        (samples_f64 * 32767).astype(np.int32), -32768, 32767
    ).astype(np.int16)
    buf = io.BytesIO()
    data_bytes = samples_i16.tobytes()
    data_size  = len(data_bytes)
    fmt_size   = 16
    riff_size  = 4 + (8 + fmt_size) + (8 + data_size)
    buf.write(struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE"))
    buf.write(struct.pack("<4sI", b"fmt ", fmt_size))
    buf.write(struct.pack(
        "<HHIIHH", 1, n_channels, sample_rate,
        sample_rate * n_channels * 2, n_channels * 2, 16
    ))
    buf.write(struct.pack("<4sI", b"data", data_size))
    buf.write(data_bytes)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Echo operations
# ---------------------------------------------------------------------------

def _add_echo(
    segment: NDArray[np.float64],
    delay: int,
    amplitude: float,
) -> NDArray[np.float64]:
    """Add a delayed, attenuated echo to a signal segment."""
    n = len(segment)
    echoed = segment.copy()
    if delay < n:
        echoed[delay:] += amplitude * segment[: n - delay]
    return echoed


def _decode_bit_from_cepstrum(
    segment: NDArray[np.float64],
    d0: int,
    d1: int,
) -> int:
    """
    Read the echo delay from the real cepstrum of a segment.
    The presence of an echo at delay d creates a peak at quefrency d.
    Returns 0 if peak at d0 is stronger, 1 if peak at d1 is stronger.
    """
    n = len(segment)
    # Power spectrum > log > IFFT = real cepstrum
    spectrum = np.fft.rfft(segment, n=n)
    log_power = np.log(np.abs(spectrum) ** 2 + 1e-10)
    cepstrum  = np.fft.irfft(log_power, n=n)[:n // 2]

    # Compare cepstrum at d0 vs d1
    peak0 = float(np.abs(cepstrum[d0])) if d0 < len(cepstrum) else 0.0
    peak1 = float(np.abs(cepstrum[d1])) if d1 < len(cepstrum) else 0.0
    return 0 if peak0 >= peak1 else 1


# ---------------------------------------------------------------------------
# Method class
# ---------------------------------------------------------------------------

@register_method
class EchoHidingMethod(BaseMethod):
    """
    Echo hiding audio steganography.

    Embeds one bit per audio segment by adding a faint echo at one of two
    delays (d0 for bit=0, d1 for bit=1).  The echo is masked by the forward
    masking property of human hearing and is imperceptible at α ≤ 0.3.
    Extraction uses real cepstrum analysis to detect which echo delay was used.
    """

    method_id    = EmbedMethod.ECHO_HIDING
    display_name = "Echo Hiding (Cepstrum)"
    description  = (
        "Embeds bits by introducing an imperceptible echo at one of two delays "
        f"(d0={_ECHO_D0}, d1={_ECHO_D1} samples).  Exploits forward auditory "
        "masking for imperceptibility.  Extracts via real cepstrum analysis. "
        "Implements Bender et al. (1996) echo hiding."
    )
    supported_carriers = frozenset({"wav"})

    # ------------------------------------------------------------------
    # capacity
    # ------------------------------------------------------------------

    def capacity(
        self,
        image: NDArray[np.uint8],
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
    ) -> CapacityReport:
        raw = image.tobytes()
        try:
            samples, _, _ = _load_wav_samples(raw)
            n_samples = len(samples)
        except Exception:
            n_samples = len(image.reshape(-1)) // 2

        n_segments = n_samples // _SEGMENT_LEN
        frac       = _CAPACITY_FRACTIONS[security_level]
        safe_bits  = int(n_segments * frac)
        max_bits   = n_segments

        return CapacityReport(
            method=self.method_id,
            max_bits=max_bits,
            safe_bits=safe_bits,
            security_level=security_level,
            psnr_estimate_db=35.0,   # Echo adds ~25-35 dB below original
            ssim_estimate=1.0,
            notes=[
                f"Segment length: {_SEGMENT_LEN} samples ({_SEGMENT_LEN/44100*1000:.1f} ms).",
                f"Echo amplitude: {_ECHO_AMPLITUDE} ({20*np.log10(_ECHO_AMPLITUDE):.1f} dB below signal).",
                f"Delays: bit0={_ECHO_D0} samples, bit1={_ECHO_D1} samples.",
                f"Bit rate ≈ {44100 // _SEGMENT_LEN * frac:.1f} bits/sec at 44100 Hz.",
            ],
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _get_segment_order(
        self, n_segments: int, password: str
    ) -> NDArray[np.int64]:
        """Password-seeded segment permutation for basic security."""
        seed = int(
            hashlib.sha256(
                f"echo_hiding:{password}:{n_segments}".encode()
            ).hexdigest(), 16
        ) % 2**32
        rng = np.random.default_rng(seed)
        return rng.permutation(n_segments)

    # ------------------------------------------------------------------
    # embed
    # ------------------------------------------------------------------

    def embed(
        self,
        image: NDArray[np.uint8],
        payload_bits: list[int],
        config: EmbedConfig,
    ) -> NDArray[np.uint8]:
        raw = image.tobytes()
        try:
            samples, sr, nch = _load_wav_samples(raw)
        except Exception:
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
            sr, nch = 44100, 1

        cap = self.capacity(image, config.security_level)
        self._validate_capacity(payload_bits, cap)

        n_segments = len(samples) // _SEGMENT_LEN
        perm       = self._get_segment_order(n_segments, config.password)

        output = samples.copy()

        for bit_idx, seg_idx in enumerate(perm[: len(payload_bits)]):
            start = seg_idx * _SEGMENT_LEN
            end   = start + _SEGMENT_LEN
            if end > len(samples):
                break

            bit    = payload_bits[bit_idx]
            delay  = _ECHO_D0 if bit == 0 else _ECHO_D1
            echoed = _add_echo(samples[start:end], delay, _ECHO_AMPLITUDE)
            output[start:end] = echoed

        wav_bytes = _save_wav_samples(output, sr, nch)
        return np.frombuffer(wav_bytes, dtype=np.uint8).copy()

    # ------------------------------------------------------------------
    # extract
    # ------------------------------------------------------------------

    def extract(
        self,
        image: NDArray[np.uint8],
        config: EmbedConfig,
    ) -> list[int]:
        raw = image.tobytes()
        try:
            samples, _, _ = _load_wav_samples(raw)
        except Exception:
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0

        cap        = self.capacity(image, config.security_level)
        n_segments = len(samples) // _SEGMENT_LEN
        perm       = self._get_segment_order(n_segments, config.password)

        bits: list[int] = []

        for seg_idx in perm[: cap.safe_bits]:
            start = seg_idx * _SEGMENT_LEN
            end   = start + _SEGMENT_LEN
            if end > len(samples):
                break
            segment = samples[start:end]
            bits.append(_decode_bit_from_cepstrum(segment, _ECHO_D0, _ECHO_D1))

        return bits
