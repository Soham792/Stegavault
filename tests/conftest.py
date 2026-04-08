from __future__ import annotations

from pathlib import Path
import shutil
import uuid

import pytest


@pytest.fixture
def tmp_path() -> Path:
    """Workspace-local replacement for pytest's tmp_path on locked-down Windows setups."""
    base = Path(__file__).resolve().parent.parent / ".codex_test_tmp"
    base.mkdir(parents=True, exist_ok=True)

    path = base / f"case-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
