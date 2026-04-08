"""
stegavault.methods.audio.phase_coding
-------------------------------------
Phase Coding Audio steganography.
Replaces the initial phase of audio segments with a secret phase.
"""

import numpy as np
from numpy.typing import NDArray
import struct

from stegavault.core.base_method import BaseMethod
from stegavault.core.models import (
    CapacityReport,
    EmbedConfig,
    EmbedMethod,
    SecurityLevel,
)
from stegavault.methods.registry import register_method
from stegavault.utils.crypto import bits_to_bytes, bytes_to_bits

@register_method
class PhaseCodingMethod(BaseMethod):
    """
    Audio Phase Coding steganography.
    Discards the original phase of the first segment and replaces it with a
    reference phase to hide data. For subsequent segments, the phase is modified
    to maintain relative phase differences.
    """

    method_id    = EmbedMethod.PHASE_CODING
    display_name = "Phase Coding (Frequency Audio)"
    description  = (
        "Hides data by modulating the relative phase of audio segments in the "
        "frequency domain. More robust than LSB against amplitude scaling."
    )
    supported_carriers = frozenset({"wav"})

    def _parse_wav(self, data: bytes) -> tuple[np.ndarray, int, int]:
        """Minimal WAV parser."""
        if len(data) < 44:
            return np.array([], dtype=np.int16), 44100, 16
        
        # RIFF header
        # fmt chunk
        fs = struct.unpack("<I", data[24:28])[0]
        # data chunk
        d_idx = data.find(b"data")
        if d_idx == -1:
            return np.array([], dtype=np.int16), fs, 16
        d_size = struct.unpack("<I", data[d_idx+4:d_idx+8])[0]
        samples = np.frombuffer(data[d_idx+8:d_idx+8+d_size], dtype=np.int16)
        return samples.copy(), fs, 16

    def _build_wav(self, samples: np.ndarray, fs: int) -> bytes:
        """Minimal WAV builder."""
        data_bytes = samples.astype(np.int16).tobytes()
        data_size  = len(data_bytes)
        fmt_size   = 16
        riff_size  = 4 + (8 + fmt_size) + (8 + data_size)
        
        import io
        buf = io.BytesIO()
        buf.write(struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE"))
        buf.write(struct.pack("<4sI", b"fmt ", fmt_size))
        buf.write(struct.pack("<HHIIHH", 1, 1, fs, fs * 2, 2, 16))
        buf.write(struct.pack("<4sI", b"data", data_size))
        buf.write(data_bytes)
        return buf.getvalue()

    def capacity(
        self,
        image: NDArray[np.uint8],
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
    ) -> CapacityReport:
        raw_bytes = bytes(image)
        samples, fs, _ = self._parse_wav(raw_bytes)
        
        # We use segments of size N
        N = 1024
        num_segments = len(samples) // N
        
        # Each segment (except first) can hold 1 bit (parity of phase shift)
        # Actually standard phase coding uses the first segment as reference.
        # Let's say one bit per segment.
        safe_bits = max(0, num_segments - 1)
        
        if security_level == SecurityLevel.HIGH:
            safe_bits //= 4
        elif security_level == SecurityLevel.MEDIUM:
            safe_bits //= 2

        return CapacityReport(
            method=self.method_id,
            max_bits=num_segments * 8, # theoretical
            safe_bits=safe_bits,
            security_level=security_level,
            psnr_estimate_db=60.0,
            ssim_estimate=0.99,
        )

    def embed(
        self,
        image: NDArray[np.uint8],
        payload_bits: list[int],
        config: EmbedConfig,
    ) -> NDArray[np.uint8]:
        raw_bytes = bytes(image)
        samples, fs, _ = self._parse_wav(raw_bytes)
        if len(samples) == 0:
            return image
        
        # Simplified Phase Coding
        N = 1024
        num_segments = len(samples) // N
        if len(payload_bits) > num_segments - 1:
            # truncate payload
            payload_bits = payload_bits[:num_segments - 1]
            
        # Reshape into segments
        data = samples[:num_segments * N].reshape((num_segments, N)).astype(np.float64)
        
        # FFT
        fft_data = np.fft.rfft(data, axis=1)
        magnitudes = np.abs(fft_data)
        phases     = np.angle(fft_data)
        
        # Encode by modifying the phases of the first N/2 segments or similar.
        # A simple way: use phase of the first segment to hide the whole payload?
        # No, that's not standard.
        # Let's use 1 bit per segment in the mid-frequency range of Phase differences.
        
        # Standard: phase of first segment is π/2 or -π/2 for bit 0/1.
        # This is quite audible.
        
        # Improved: for each segment i, set a certain frequency phase based on bit i.
        # Use bins 40-70 (higher frequency, more stable in short FFTs)
        for i, bit in enumerate(payload_bits):
            # π/2 for 1, -π/2 for 0
            target = (np.pi / 2.0) if bit == 1 else (-np.pi / 2.0)
            phases[i+1, 40:70] = target 
            
        # Reconstruct
        new_fft = magnitudes * np.exp(1j * phases)
        # irfft is the inverse of rfft; ensures real output
        new_data = np.fft.irfft(new_fft, axis=1)
        
        # Flatten and repack with clipping to prevent overflow distortion
        stego_samples = np.clip(new_data.flatten(), -32768, 32767).astype(np.int16)
        # Pad if original samples were longer
        if len(samples) > len(stego_samples):
            stego_samples = np.concatenate([stego_samples, samples[len(stego_samples):]])
            
        out_bytes = self._build_wav(stego_samples, fs)
        return np.frombuffer(out_bytes, dtype=np.uint8).copy()

    def extract(
        self,
        image: NDArray[np.uint8],
        config: EmbedConfig,
    ) -> list[int]:
        raw_bytes = bytes(image)
        samples, fs, _ = self._parse_wav(raw_bytes)
        if len(samples) == 0:
            return []
            
        N = 1024
        num_segments = len(samples) // N
        data = samples[:num_segments * N].reshape((num_segments, N)).astype(np.float64)
        
        fft_data = np.fft.rfft(data, axis=1)
        phases   = np.angle(fft_data)
        
        extracted = []
        for i in range(1, num_segments):
            # Check the same mid-frequency band used in embed
            avg_phase = np.mean(phases[i, 40:70])
            bit = 1 if avg_phase > 0 else 0
            extracted.append(bit)
            
        return extracted
