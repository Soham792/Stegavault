from numpy.typing import NDArray
import numpy as np
import binascii

from stegavault.core.base_method import BaseMethod
from stegavault.core.models import CapacityReport, EmbedConfig, EmbedMethod, SecurityLevel
from stegavault.methods.registry import register_method
from stegavault.utils.crypto import bits_to_bytes, bytes_to_bits

@register_method
class HtmlSemantic(BaseMethod):
    method_id = EmbedMethod.HTML_SEMANTIC
    display_name = "HTML Semantic Injection"
    description = "Hides data securely within HTML comment structures."
    supported_carriers = frozenset({"html"})

    def capacity(
        self,
        image: NDArray[np.uint8],
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
    ) -> CapacityReport:
        safe = 10 * 1024 * 1024 * 8
        return CapacityReport(
            method=self.method_id,
            max_bits=safe,
            safe_bits=safe,
            security_level=security_level,
            psnr_estimate_db=100.0,
            notes=["Injects Hex-encoded data into an HTML comment at the end of the document."],
        )

    def embed(
        self,
        image: NDArray[np.uint8],
        payload_bits: list[int],
        config: EmbedConfig,
    ) -> NDArray[np.uint8]:
        self._validate_capacity(payload_bits, self.capacity(image))
        payload_bytes = bits_to_bytes(payload_bits)
        
        # Hex encode to ensure it's safe for ASCII/UTF-8 HTML
        hex_data = binascii.hexlify(payload_bytes).decode("ascii")
        comment_bytes = f"\n<!-- stegavault_meta: {hex_data} -->\n".encode("utf-8")
        
        stego_bytes = image.tobytes() + comment_bytes
        return np.frombuffer(stego_bytes, dtype=np.uint8)

    def extract(
        self,
        image: NDArray[np.uint8],
        config: EmbedConfig,
    ) -> list[int]:
        raw = image.tobytes().decode("utf-8", errors="ignore")
        marker = "<!-- stegavault_meta: "
        idx = raw.rfind(marker)
        if idx == -1:
            return []
            
        start = idx + len(marker)
        end = raw.find(" -->", start)
        if end == -1:
            return []
            
        hex_data = raw[start:end]
        try:
            payload_bytes = binascii.unhexlify(hex_data)
            return bytes_to_bits(payload_bytes)
        except binascii.Error:
            return []
