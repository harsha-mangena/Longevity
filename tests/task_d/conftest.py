from __future__ import annotations

from pathlib import Path

import pytest
import vcr


@pytest.fixture()
def vcr_instance() -> vcr.VCR:
    cassette_dir = Path(__file__).parent / "cassettes"
    cassette_dir.mkdir(parents=True, exist_ok=True)
    return vcr.VCR(
        cassette_library_dir=str(cassette_dir),
        record_mode="once",
        match_on=["method", "scheme", "host", "port", "path", "query"],
    )
