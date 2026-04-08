from numpy.typing import NDArray
import numpy as np

from stegavault.core.base_method import BaseMethod
from stegavault.core.models import CapacityReport, EmbedConfig, EmbedMethod, SecurityLevel
from stegavault.methods.registry import register_method
from stegavault.utils.crypto import bits_to_bytes, bytes_to_bits

@register_method
class PdfMeta(BaseMethod):
    method_id = EmbedMethod.PDF_META
    display_name = "PDF Metadata (EOF Injection)"
    description = "Embeds data safely past the logical End-Of-File (EOF) marker in PDFs."
    supported_carriers = frozenset({"pdf"})

    def capacity(
        self,
        image: NDArray[np.uint8],
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
    ) -> CapacityReport:
        # Appending does not strictly have a capacity limit beyond file size limits.
        # But realistically we bound it to 10MB to avoid crazy file sizes.
        safe = 10 * 1024 * 1024 * 8
        return CapacityReport(
            method=self.method_id,
            max_bits=safe,
            safe_bits=safe,
            security_level=security_level,
            psnr_estimate_db=100.0,
            notes=["Uses EOF appending. Does not affect PDF visual rendering."],
        )

    def embed(
        self,
        image: NDArray[np.uint8],
        payload_bits: list[int],
        config: EmbedConfig,
    ) -> NDArray[np.uint8]:
        self._validate_capacity(payload_bits, self.capacity(image))
        payload_bytes = bits_to_bytes(payload_bits)
        
        # Append an identifiable marker to make extraction robust
        marker = b"STEGPDF"
        # Format: [original_pdf] [marker] [payload_bytes]
        stego_bytes = image.tobytes() + marker + payload_bytes
        
        return np.frombuffer(stego_bytes, dtype=np.uint8)

    def extract(
        self,
        image: NDArray[np.uint8],
        config: EmbedConfig,
    ) -> list[int]:
        raw_bytes = image.tobytes()
        marker = b"STEGPDF"
        idx = raw_bytes.rfind(marker)
        if idx == -1:
            return []
            
        payload_bytes = raw_bytes[idx + len(marker):]
        return bytes_to_bits(payload_bytes)
