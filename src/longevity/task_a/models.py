from __future__ import annotations

from datetime import datetime
from typing import Any, NewType

from pydantic import BaseModel, ConfigDict, Field

PredictionId = NewType("PredictionId", str)


class PredictionPayload(BaseModel):
    model_config = ConfigDict(extra="allow")

    probability: float = Field(..., ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class OutcomePayload(BaseModel):
    model_config = ConfigDict(extra="allow")

    label: int = Field(..., ge=0, le=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PredictionRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: PredictionId
    model_id: str
    dataset_hash: str
    prediction: dict[str, Any]
    content_hash: str
    registered_at: datetime


class OutcomeRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    prediction_id: PredictionId
    outcome: dict[str, Any]
    observed_at: datetime
    recorded_at: datetime


class CalibrationBin(BaseModel):
    model_config = ConfigDict(frozen=True)

    bin_index: int
    lower: float
    upper: float
    count: int
    avg_pred: float | None
    avg_obs: float | None


class CalibrationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_id: str
    time_window: tuple[datetime, datetime]
    registered_count: int
    realized_count: int
    calibration_curve: list[CalibrationBin]
    brier_score: float | None
    ece: float | None
