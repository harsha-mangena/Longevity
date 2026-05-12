"""Tests for Task A utility functions."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from longevity.task_a.utils import canonical_json, prediction_content_hash, to_utc


def test_content_hash_deterministic() -> None:
    """Same inputs must always produce the same SHA-256 hash."""
    hash_one = prediction_content_hash("model-1", "ds-hash", {"probability": 0.42})
    hash_two = prediction_content_hash("model-1", "ds-hash", {"probability": 0.42})
    assert hash_one == hash_two
    assert len(hash_one) == 64  # SHA-256 hex length


def test_content_hash_differs_for_different_inputs() -> None:
    """Different inputs must produce different hashes."""
    hash_one = prediction_content_hash("model-1", "ds-hash", {"probability": 0.42})
    hash_two = prediction_content_hash("model-2", "ds-hash", {"probability": 0.42})
    assert hash_one != hash_two


def test_canonical_json_ordering() -> None:
    """Keys must be sorted regardless of insertion order."""
    result_one = canonical_json({"b": 2, "a": 1})
    result_two = canonical_json({"a": 1, "b": 2})
    assert result_one == result_two
    assert result_one == '{"a":1,"b":2}'


def test_to_utc_rejects_naive_when_not_allowed() -> None:
    """Naive datetimes must raise ValueError when allow_naive=False."""
    naive = datetime(2025, 1, 1, 12, 0, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        to_utc(naive, "test_field", allow_naive=False)


def test_to_utc_accepts_naive_when_allowed() -> None:
    """Naive datetimes should be treated as UTC when allow_naive=True."""
    naive = datetime(2025, 1, 1, 12, 0, 0)
    result = to_utc(naive, "test_field", allow_naive=True)
    assert result.tzinfo is not None
    assert result.tzinfo == timezone.utc
