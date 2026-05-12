"""Prospective simulation harness with pre-registration.

Provides :class:`PredictionHarness`, the main entry point for registering
predictions before outcomes are observed, recording outcomes, and
producing calibration reports.  The harness enforces temporal ordering
and immutability invariants to prevent backfilling.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Callable
from uuid import uuid4

import numpy as np

from .dao import PredictionStore, SqlAlchemyPredictionStore, create_sqlite_engine
from .errors import OutcomeAlreadyRecordedError, OutcomeTimestampError, PredictionNotFoundError
from .models import CalibrationBin, CalibrationReport, OutcomePayload, PredictionId, PredictionPayload
from .utils import prediction_content_hash, to_utc, utc_now


class PredictionHarness:
    """Core harness for prospective prediction registration and calibration.

    Predictions are stored append-only with a SHA-256 content hash.
    Any attempt to update a registered prediction raises
    :class:`ImmutablePredictionError`.  Outcomes must have an
    ``observed_at`` timestamp *strictly after* the registration
    timestamp — equal timestamps are rejected.
    """
    def __init__(
        self,
        store: PredictionStore,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._store = store
        self._clock = clock
        self._store.init_schema()

    def register_prediction(self, model_id: str, dataset_hash: str, prediction: dict) -> PredictionId:
        if not model_id:
            raise ValueError("model_id is required")
        if not dataset_hash:
            raise ValueError("dataset_hash is required")
        payload = PredictionPayload.model_validate(prediction)
        registered_at = to_utc(self._clock(), "registered_at", allow_naive=False)
        content_hash = prediction_content_hash(
            model_id=model_id,
            dataset_hash=dataset_hash,
            prediction=payload.model_dump(),
        )
        prediction_id = PredictionId(str(uuid4()))
        record = self._store.insert_prediction(
            prediction_id=prediction_id,
            model_id=model_id,
            dataset_hash=dataset_hash,
            prediction=payload.model_dump(),
            content_hash=content_hash,
            registered_at=registered_at,
        )
        return record.id

    def record_outcome(
        self, prediction_id: PredictionId, outcome: dict, observed_at: datetime
    ) -> None:
        payload = OutcomePayload.model_validate(outcome)
        observed_at = to_utc(observed_at, "observed_at", allow_naive=False)
        prediction = self._store.get_prediction(prediction_id)
        if prediction is None:
            raise PredictionNotFoundError("Prediction id not found")
        registered_at = to_utc(prediction.registered_at, "registered_at", allow_naive=True)
        if observed_at <= registered_at:
            raise OutcomeTimestampError(
                "Outcome observed_at must be strictly after registration timestamp"
            )
        if self._store.get_outcome(prediction_id) is not None:
            raise OutcomeAlreadyRecordedError("Outcome already recorded for prediction")
        self._store.insert_outcome(
            prediction_id=prediction_id,
            outcome=payload.model_dump(),
            observed_at=observed_at,
            recorded_at=to_utc(self._clock(), "recorded_at", allow_naive=False),
        )

    def calibration_report(
        self, model_id: str, time_window: tuple[datetime, datetime]
    ) -> CalibrationReport:
        start, end = time_window
        start = to_utc(start, "time_window.start", allow_naive=False)
        end = to_utc(end, "time_window.end", allow_naive=False)
        if end <= start:
            raise ValueError("time_window end must be after start")
        predictions = self._store.list_predictions(model_id, start, end)
        outcomes = self._store.list_outcomes([p.id for p in predictions])
        pairs: list[tuple[float, int]] = []
        for prediction in predictions:
            outcome = outcomes.get(prediction.id)
            if outcome is None:
                continue
            pred_payload = PredictionPayload.model_validate(prediction.prediction)
            outcome_payload = OutcomePayload.model_validate(outcome.outcome)
            pairs.append((pred_payload.probability, outcome_payload.label))

        calibration_curve = _build_calibration_curve(pairs)
        brier_score = _brier_score(pairs)
        ece = _expected_calibration_error(pairs, calibration_curve)

        return CalibrationReport(
            model_id=model_id,
            time_window=(start, end),
            registered_count=len(predictions),
            realized_count=len(pairs),
            calibration_curve=calibration_curve,
            brier_score=brier_score,
            ece=ece,
        )


def _build_calibration_curve(pairs: list[tuple[float, int]]) -> list[CalibrationBin]:
    bins = [
        {"count": 0, "pred_sum": 0.0, "obs_sum": 0.0}
        for _ in range(10)
    ]
    for probability, label in pairs:
        bin_index = min(int(probability * 10), 9)
        bin_state = bins[bin_index]
        bin_state["count"] += 1
        bin_state["pred_sum"] += probability
        bin_state["obs_sum"] += label

    curve: list[CalibrationBin] = []
    for index, bin_state in enumerate(bins):
        count = bin_state["count"]
        avg_pred = bin_state["pred_sum"] / count if count else None
        avg_obs = bin_state["obs_sum"] / count if count else None
        curve.append(
            CalibrationBin(
                bin_index=index,
                lower=index / 10.0,
                upper=(index + 1) / 10.0,
                count=count,
                avg_pred=avg_pred,
                avg_obs=avg_obs,
            )
        )
    return curve


def _brier_score(pairs: list[tuple[float, int]]) -> float | None:
    if not pairs:
        return None
    probs = np.array([p for p, _ in pairs], dtype=float)
    labels = np.array([y for _, y in pairs], dtype=float)
    return float(np.mean((probs - labels) ** 2))


def _expected_calibration_error(
    pairs: list[tuple[float, int]], curve: list[CalibrationBin]
) -> float | None:
    if not pairs:
        return None
    total = len(pairs)
    ece = 0.0
    for bin_state in curve:
        if bin_state.count == 0:
            continue
        ece += abs(bin_state.avg_pred - bin_state.avg_obs) * (
            bin_state.count / total
        )
    return float(ece)


_DEFAULT_DB_URL = os.getenv("LONGEVITY_TASK_A_DB_URL", "sqlite:///./task_a.db")
_default_harness: PredictionHarness | None = None


def get_default_harness() -> PredictionHarness:
    global _default_harness
    if _default_harness is None:
        engine = create_sqlite_engine(_DEFAULT_DB_URL)
        store = SqlAlchemyPredictionStore(engine)
        _default_harness = PredictionHarness(store)
    return _default_harness


def register_prediction(model_id: str, dataset_hash: str, prediction: dict) -> PredictionId:
    return get_default_harness().register_prediction(model_id, dataset_hash, prediction)


def record_outcome(prediction_id: PredictionId, outcome: dict, observed_at: datetime) -> None:
    get_default_harness().record_outcome(prediction_id, outcome, observed_at)


def calibration_report(
    model_id: str, time_window: tuple[datetime, datetime]
) -> CalibrationReport:
    return get_default_harness().calibration_report(model_id, time_window)
