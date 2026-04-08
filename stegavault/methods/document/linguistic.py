from numpy.typing import NDArray
import numpy as np

from stegavault.core.base_method import BaseMethod
from stegavault.core.models import CapacityReport, EmbedConfig, EmbedMethod, SecurityLevel
from stegavault.methods.registry import register_method

@register_method
class LinguisticWhitespace(BaseMethod):
    method_id = EmbedMethod.LINGUISTIC
    display_name = "Linguistic Whitespace"
    description = "Hides data using trailing spaces and tabs (whitespace steganography)."
    supported_carriers = frozenset({"txt", "md"})

    def capacity(
        self,
        image: NDArray[np.uint8],
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
    ) -> CapacityReport:
        # Unbounded capacity theoretically, but let's bound it to generic text size
        safe = max(2048, len(image) * 2) 
        return CapacityReport(
            method=self.method_id,
            max_bits=safe,
            safe_bits=safe,
            security_level=security_level,
            psnr_estimate_db=100.0,
            notes=["Appends whitespace to the end of the file. Theoretically unbounded."],
        )

    def embed(
        self,
        image: NDArray[np.uint8],
        payload_bits: list[int],
        config: EmbedConfig,
    ) -> NDArray[np.uint8]:
        self._validate_capacity(payload_bits, self.capacity(image))
        # Trim existing trailing whitespace to prevent corruption of the bitstream
        raw_trimmed = bytes(image).rstrip(b" \t\n\r")
        # 0 -> ' ' (32), 1 -> '\t' (9)
        ws = np.array([32 if b == 0 else 9 for b in payload_bits], dtype=np.uint8)
        return np.concatenate([np.frombuffer(raw_trimmed, dtype=np.uint8), ws])

    def extract(
        self,
        image: NDArray[np.uint8],
        config: EmbedConfig,
    ) -> list[int]:
        # Extract bits from trailing spaces and tabs
        bits = []
        # Go backwards to find the whitespace segment
        for i in range(len(image) - 1, -1, -1):
            val = image[i]
            if val == 32:
                bits.append(0)
            elif val == 9:
                bits.append(1)
            else:
                break
        
        # We collected backwards, so reverse to get original order
        return bits[::-1]
