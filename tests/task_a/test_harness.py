from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from longevity.task_a.errors import (
    OutcomeAlreadyRecordedError,
    OutcomeTimestampError,
    PredictionNotFoundError,
)
from longevity.task_a.models import PredictionPayload
from longevity.task_a.utils import prediction_content_hash, to_utc


def test_register_prediction_stores_record(harness, store) -> None:
    prediction = {"probability": 0.7, "metadata": {"run": 1}}
    prediction_id = harness.register_prediction("model-1", "hash-1", prediction)

    record = store.get_prediction(prediction_id)
    assert record is not None
    assert record.model_id == "model-1"
    assert record.dataset_hash == "hash-1"
    assert record.prediction == prediction

    expected_hash = prediction_content_hash(
        "model-1", "hash-1", PredictionPayload.model_validate(prediction).model_dump()
    )
    assert record.content_hash == expected_hash


def test_register_prediction_hash_deterministic(harness, store) -> None:
    prediction = {"probability": 0.25}
    prediction_id_one = harness.register_prediction("model-1", "hash-1", prediction)
    prediction_id_two = harness.register_prediction("model-1", "hash-1", prediction)

    record_one = store.get_prediction(prediction_id_one)
    record_two = store.get_prediction(prediction_id_two)

    assert record_one is not None and record_two is not None
    assert record_one.content_hash == record_two.content_hash


def test_register_prediction_invalid_probability_raises(harness) -> None:
    with pytest.raises(ValidationError):
        harness.register_prediction("model-1", "hash-1", {"probability": 1.5})


def test_register_prediction_missing_dataset_hash_raises(harness) -> None:
    with pytest.raises(ValueError):
        harness.register_prediction("model-1", "", {"probability": 0.4})


def test_record_outcome_success(harness, store) -> None:
    prediction_id = harness.register_prediction("model-1", "hash-1", {"probability": 0.6})
    record = store.get_prediction(prediction_id)
    assert record is not None

    registered_at = to_utc(record.registered_at, "registered_at", allow_naive=True)
    observed_at = registered_at + timedelta(seconds=1)

    harness.record_outcome(prediction_id, {"label": 1}, observed_at)

    outcome = store.get_outcome(prediction_id)
    assert outcome is not None
    assert outcome.outcome["label"] == 1


def test_record_outcome_invalid_label_raises(harness) -> None:
    prediction_id = harness.register_prediction("model-1", "hash-1", {"probability": 0.6})
    with pytest.raises(ValidationError):
        harness.record_outcome(
            prediction_id,
            {"label": 2},
            datetime.now(timezone.utc) + timedelta(seconds=5),
        )


def test_record_outcome_prediction_not_found(harness) -> None:
    with pytest.raises(PredictionNotFoundError):
        harness.record_outcome(
            "missing", {"label": 1}, datetime.now(timezone.utc) + timedelta(seconds=5)
        )


def test_record_outcome_observed_before_registration_raises(harness, store) -> None:
    prediction_id = harness.register_prediction("model-1", "hash-1", {"probability": 0.6})
    record = store.get_prediction(prediction_id)
    assert record is not None

    registered_at = to_utc(record.registered_at, "registered_at", allow_naive=True)
    observed_at = registered_at - timedelta(seconds=1)

    with pytest.raises(OutcomeTimestampError):
        harness.record_outcome(prediction_id, {"label": 1}, observed_at)


def test_record_outcome_duplicate_raises(harness, store) -> None:
    prediction_id = harness.register_prediction("model-1", "hash-1", {"probability": 0.6})
    record = store.get_prediction(prediction_id)
    assert record is not None

    registered_at = to_utc(record.registered_at, "registered_at", allow_naive=True)
    observed_at = registered_at + timedelta(seconds=2)

    harness.record_outcome(prediction_id, {"label": 1}, observed_at)

    with pytest.raises(OutcomeAlreadyRecordedError):
        harness.record_outcome(prediction_id, {"label": 1}, observed_at + timedelta(seconds=1))


def test_record_outcome_observed_at_equals_registration_raises(harness, store) -> None:
    """Outcome timestamp exactly equal to registration must be rejected."""
    prediction_id = harness.register_prediction("model-1", "hash-1", {"probability": 0.6})
    record = store.get_prediction(prediction_id)
    assert record is not None

    registered_at = to_utc(record.registered_at, "registered_at", allow_naive=True)
    # Exact same timestamp — spec says "≤ registration" must error
    with pytest.raises(OutcomeTimestampError):
        harness.record_outcome(prediction_id, {"label": 1}, registered_at)


def test_register_prediction_missing_probability_raises(harness) -> None:
    """A prediction dict without the required 'probability' key must raise."""
    with pytest.raises(ValidationError):
        harness.register_prediction("model-1", "hash-1", {"metadata": {"run": 1}})


def test_register_prediction_empty_model_id_raises(harness) -> None:
    """An empty model_id string must raise ValueError."""
    with pytest.raises(ValueError):
        harness.register_prediction("", "hash-1", {"probability": 0.5})
