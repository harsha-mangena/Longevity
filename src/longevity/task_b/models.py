from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class InputSource(str, Enum):
    INTERNAL = "internal"
    PARTNER = "partner"
    EXTERNAL = "external"
    UNKNOWN = "unknown"


class Verdict(str, Enum):
    ALLOW = "ALLOW"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class InstituteInput(BaseModel):
    model_config = ConfigDict(extra="allow")

    text: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DetectorScore(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    score: float
    threshold: float | None
    flagged: bool
    details: dict[str, Any] = Field(default_factory=dict)


class ScreenExplanation(BaseModel):
    model_config = ConfigDict(frozen=True)

    summary: str
    flags: list[str]
    details: dict[str, Any]


class ScreenResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    verdict: Verdict
    subscores: dict[str, DetectorScore]
    explanation: ScreenExplanation
