"""
stegavault.core.base_method
---------------------------
Abstract base class that every embedding method must implement.

New methods
-----------
To add a new method, subclass :class:`BaseMethod` and implement:

    * ``capacity(image, security_level)``  →  CapacityReport
    * ``embed(image, payload_bits, config)``  →  NDArray[uint8]
    * ``extract(image, config)``  →  list[int]

Register your class in :mod:`stegavault.methods.registry`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray

from stegavault.core.models import (
    CapacityReport,
    EmbedConfig,
    EmbedMethod,
    SecurityLevel,
)


class BaseMethod(ABC):
    """
    Abstract base class for all StegaVault embedding methods.

    Each concrete subclass represents one algorithm (e.g. Adaptive LSB,
    PVD-Plus, HILL cost).  The :class:`~stegavault.core.engine.StegaCore`
    engine dispatches to the correct subclass at runtime.

    Methods that operate on images receive and return **uint8 ndarrays**.
    The engine handles all I/O, encryption, and ECC wrapping.
    """

    #: Must match the EmbedMethod enum value for this algorithm.
    method_id: EmbedMethod

    #: Human-readable name shown in CLI / TUI / Web UI.
    display_name: str = ""

    #: Short description for --help output and UI tooltips.
    description: str = ""

    #: Supported CarrierType values (subclass sets this).
    supported_carriers: frozenset[str] = frozenset()

    def __init__(self, **kwargs: Any) -> None:
        self._params = kwargs

    # ------------------------------------------------------------------
    # Abstract interface — every method must implement these three
    # ------------------------------------------------------------------

    @abstractmethod
    def capacity(
        self,
        image: NDArray[np.uint8],
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
    ) -> CapacityReport:
        """
        Estimate the number of bits that can be safely embedded.

        Parameters
        ----------
        image:          The cover image (H×W×C uint8 ndarray).
        security_level: Controls the capacity / imperceptibility tradeoff.

        Returns
        -------
        CapacityReport with safe_bits, PSNR estimate, and SSIM estimate.
        """

    @abstractmethod
    def embed(
        self,
        image: NDArray[np.uint8],
        payload_bits: list[int],
        config: EmbedConfig,
    ) -> NDArray[np.uint8]:
        """
        Embed *payload_bits* into *image* and return the stego image.

        The engine has already: encrypted the payload, added ECC, and
        prepended the length header.  The method receives raw bits.

        Parameters
        ----------
        image:        Cover image (uint8 ndarray, unmodified).
        payload_bits: List of 0/1 integers to embed.
        config:       Full EmbedConfig (method-specific params in
                      config.custom_params).

        Returns
        -------
        Stego image as uint8 ndarray of the same shape as *image*.
        """

    @abstractmethod
    def extract(
        self,
        image: NDArray[np.uint8],
        config: EmbedConfig,
    ) -> list[int]:
        """
        Extract embedded bits from a stego image.

        The engine will handle ECC decoding and decryption after this call.

        Parameters
        ----------
        image:  Suspected stego image (uint8 ndarray).
        config: EmbedConfig — must include the same method and password
                used during embedding.

        Returns
        -------
        List of extracted bits (0/1 integers).
        """

    # ------------------------------------------------------------------
    # Helpers available to all subclasses
    # ------------------------------------------------------------------

    def _to_gray(self, image: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Convert RGB(A) to grayscale using ITU-R BT.601."""
        if image.ndim == 2:
            return image
        weights = np.array([0.299, 0.587, 0.114], dtype=np.float64)
        return (image[:, :, :3].astype(np.float64) @ weights).astype(np.uint8)

    def _validate_capacity(
        self,
        payload_bits: list[int],
        report: CapacityReport,
    ) -> None:
        """Raise CapacityError if payload exceeds safe capacity."""
        from stegavault.core.exceptions import CapacityError
        needed = len(payload_bits)
        if needed > report.safe_bits:
            raise CapacityError(needed, report.safe_bits, self.method_id.value)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} method_id={self.method_id.value!r}>"
