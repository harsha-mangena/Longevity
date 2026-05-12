from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from longevity.task_a.harness import PredictionHarness
from longevity.task_a.utils import to_utc


def test_calibration_counts(store) -> None:
    harness = PredictionHarness(store)
    prediction_one = harness.register_prediction("model-1", "hash-1", {"probability": 0.1})
    prediction_two = harness.register_prediction("model-1", "hash-1", {"probability": 0.9})
    harness.register_prediction("model-1", "hash-1", {"probability": 0.3})

    record = store.get_prediction(prediction_one)
    assert record is not None
    registered_at = to_utc(record.registered_at, "registered_at", allow_naive=True)
    observed_at = registered_at + timedelta(seconds=5)
    harness.record_outcome(prediction_one, {"label": 0}, observed_at)

    record = store.get_prediction(prediction_two)
    assert record is not None
    registered_at = to_utc(record.registered_at, "registered_at", allow_naive=True)
    observed_at = registered_at + timedelta(seconds=5)
    harness.record_outcome(prediction_two, {"label": 1}, observed_at)

    start = datetime.now(timezone.utc) - timedelta(days=1)
    end = datetime.now(timezone.utc) + timedelta(days=1)

    report = harness.calibration_report("model-1", (start, end))
    assert report.registered_count == 3
    assert report.realized_count == 2


def test_calibration_filters_by_model(store) -> None:
    harness = PredictionHarness(store)
    harness.register_prediction("model-1", "hash-1", {"probability": 0.1})
    harness.register_prediction("model-2", "hash-1", {"probability": 0.9})

    start = datetime.now(timezone.utc) - timedelta(days=1)
    end = datetime.now(timezone.utc) + timedelta(days=1)

    report = harness.calibration_report("model-1", (start, end))
    assert report.registered_count == 1


def test_calibration_time_window(store) -> None:
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    times = [
        base,
        base + timedelta(days=1),
        base + timedelta(days=2),
        base + timedelta(days=3),
        base + timedelta(days=4),
        base + timedelta(days=5),
        base + timedelta(days=6),
    ]

    def clock() -> datetime:
        return times.pop(0)

    harness = PredictionHarness(store, clock=clock)
    first = harness.register_prediction("model-1", "hash-1", {"probability": 0.1})
    second = harness.register_prediction("model-1", "hash-1", {"probability": 0.9})
    harness.register_prediction("model-1", "hash-1", {"probability": 0.3})

    record = store.get_prediction(first)
    assert record is not None
    registered_at = to_utc(record.registered_at, "registered_at", allow_naive=True)
    harness.record_outcome(first, {"label": 0}, registered_at + timedelta(hours=1))

    record = store.get_prediction(second)
    assert record is not None
    registered_at = to_utc(record.registered_at, "registered_at", allow_naive=True)
    harness.record_outcome(second, {"label": 1}, registered_at + timedelta(hours=1))

    report = harness.calibration_report(
        "model-1", (base + timedelta(hours=12), base + timedelta(days=1, hours=12))
    )
    assert report.registered_count == 1
    assert report.realized_count == 1


def test_calibration_known_fixture_math(store) -> None:
    harness = PredictionHarness(store)
    probabilities = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    labels = [0, 0, 0, 1, 0, 1, 1, 1, 1, 1]

    prediction_ids = []
    for probability in probabilities:
        prediction_ids.append(
            harness.register_prediction("model-1", "hash-1", {"probability": probability})
        )

    for prediction_id, label in zip(prediction_ids, labels, strict=True):
        record = store.get_prediction(prediction_id)
        assert record is not None
        registered_at = to_utc(record.registered_at, "registered_at", allow_naive=True)
        observed_at = registered_at + timedelta(seconds=5)
        harness.record_outcome(prediction_id, {"label": label}, observed_at)

    start = datetime.now(timezone.utc) - timedelta(days=1)
    end = datetime.now(timezone.utc) + timedelta(days=1)

    report = harness.calibration_report("model-1", (start, end))

    assert report.brier_score == pytest.approx(0.1125, rel=1e-6)
    assert report.ece == pytest.approx(0.28, rel=1e-6)


def test_calibration_curve_bins(store) -> None:
    harness = PredictionHarness(store)
    prediction_id = harness.register_prediction("model-1", "hash-1", {"probability": 1.0})
    record = store.get_prediction(prediction_id)
    assert record is not None

    registered_at = to_utc(record.registered_at, "registered_at", allow_naive=True)
    observed_at = registered_at + timedelta(seconds=5)
    harness.record_outcome(prediction_id, {"label": 1}, observed_at)

    start = datetime.now(timezone.utc) - timedelta(days=1)
    end = datetime.now(timezone.utc) + timedelta(days=1)

    report = harness.calibration_report("model-1", (start, end))
    last_bin = report.calibration_curve[-1]
    assert last_bin.count == 1
    assert last_bin.avg_pred == 1.0
    assert last_bin.avg_obs == 1.0


def test_calibration_empty_window_returns_zero_counts(store) -> None:
    """A time window containing no predictions should return zero counts."""
    harness = PredictionHarness(store)
    harness.register_prediction("model-1", "hash-1", {"probability": 0.5})

    # Window entirely in the past — no predictions registered there
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    end = datetime(2020, 1, 2, tzinfo=timezone.utc)

    report = harness.calibration_report("model-1", (start, end))
    assert report.registered_count == 0
    assert report.realized_count == 0
    assert report.brier_score is None
    assert report.ece is None


def test_calibration_no_outcomes_returns_none_scores(store) -> None:
    """Predictions without outcomes should yield None for Brier and ECE."""
    harness = PredictionHarness(store)
    harness.register_prediction("model-1", "hash-1", {"probability": 0.3})
    harness.register_prediction("model-1", "hash-1", {"probability": 0.7})

    start = datetime.now(timezone.utc) - timedelta(days=1)
    end = datetime.now(timezone.utc) + timedelta(days=1)

    report = harness.calibration_report("model-1", (start, end))
    assert report.registered_count == 2
    assert report.realized_count == 0
    assert report.brier_score is None
    assert report.ece is None
