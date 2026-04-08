"""
stegavault.methods.registry
----------------------------
Central registry that maps EmbedMethod enum values to concrete method classes.

Plugin API
----------
Third-party plugins register themselves by calling :func:`register_method`
at import time, or by placing a class with a ``method_id`` attribute inside
the ``plugins/`` directory (auto-discovered on startup).

Example plugin (plugins/my_method.py)
--------------------------------------
    from stegavault.methods.registry import register_method
    from stegavault.core.base_method import BaseMethod
    from stegavault.core.models import EmbedMethod

    class MyMethod(BaseMethod):
        method_id = EmbedMethod.ADAPTIVE_LSB  # override an existing or add new

    register_method(MyMethod)
"""

from __future__ import annotations

import importlib
import logging
from typing import TYPE_CHECKING

from stegavault.core.models import EmbedMethod

if TYPE_CHECKING:
    from stegavault.core.base_method import BaseMethod

log = logging.getLogger(__name__)

# method_id → class
_REGISTRY: dict[EmbedMethod, type[BaseMethod]] = {}


def register_method(cls: type[BaseMethod]) -> type[BaseMethod]:
    """
    Register a method class.  Can be used as a class decorator.

    >>> @register_method
    ... class MyMethod(BaseMethod):
    ...     method_id = EmbedMethod.ADAPTIVE_LSB
    """
    if not hasattr(cls, "method_id"):
        raise AttributeError(f"{cls.__name__} must define a `method_id` attribute.")
    _REGISTRY[cls.method_id] = cls
    log.debug("Registered method: %s → %s", cls.method_id.value, cls.__name__)
    return cls


def get_method(method_id: EmbedMethod) -> BaseMethod:
    """
    Instantiate and return the method for *method_id*.

    Raises
    ------
    KeyError  if the method is not registered.
    """
    if method_id not in _REGISTRY:
        raise KeyError(
            f"Method {method_id.value!r} is not registered.  "
            f"Available: {[m.value for m in _REGISTRY]}"
        )
    return _REGISTRY[method_id]()


def list_methods() -> list[dict[str, str]]:
    """Return a list of dicts describing all registered methods (for CLI/TUI)."""
    _auto_discover()   # ensure all built-ins are registered before listing
    return [
        {
            "id":          m.method_id.value,
            "name":        m.display_name or m.method_id.value,
            "description": m.description,
            "carriers":    ", ".join(sorted(m.supported_carriers)),
        }
        for m in _REGISTRY.values()
    ]


def _auto_discover() -> None:
    """
    Import all built-in method modules so their @register_method decorators run.
    Idempotent: subsequent calls are no-ops once all modules are loaded.
    """
    builtin_modules = [
        # Phase 1 — Spatial
        "stegavault.methods.spatial.adaptive_lsb",
        "stegavault.methods.spatial.pvd_plus",
        "stegavault.methods.spatial.hill_cost",
        # Phase 2 — Frequency
        "stegavault.methods.frequency.dct_jsteg",
        "stegavault.methods.frequency.dwt_subband",
        "stegavault.methods.frequency.spread_spectrum",
        # Phase 2 — Audio
        "stegavault.methods.audio.lsb_audio",
        "stegavault.methods.audio.phase_coding",
        # Phase 6 — Matrix encoding, JPEG-robust, Echo hiding
        "stegavault.methods.spatial.matrix_f5",
        "stegavault.methods.frequency.jpeg_robust",
        "stegavault.methods.audio.echo_hiding",
        # Phase 7 — Document and Video methods
        "stegavault.methods.document.linguistic",
        "stegavault.methods.document.pdf_meta",
        "stegavault.methods.document.html_semantic",
        "stegavault.methods.video.video_lsb",
        "stegavault.methods.video.motion_vector",
        # Phase 8 — Advanced: STC, Network, H.264, CNN-ready
        "stegavault.methods.spatial.hill_stc",
        "stegavault.methods.network.tcp_isn",
        "stegavault.methods.video.h264_nal",
    ]
    for module_path in builtin_modules:
        try:
            importlib.import_module(module_path)
        except ImportError as exc:
            log.warning("Could not load built-in method module %s: %s", module_path, exc)
