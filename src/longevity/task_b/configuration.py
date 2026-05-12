from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from importlib import resources

import yaml
from pydantic import BaseModel, Field


class DirectionalityRule(BaseModel):
    pattern: str
    reason: str
    severity: float = Field(..., ge=0.0, le=1.0)


class DirectionalityConfig(BaseModel):
    objective: str
    prohibited: list[DirectionalityRule] = Field(default_factory=list)
    soft_prohibited: list[DirectionalityRule] = Field(default_factory=list)
    priority_injection: list[DirectionalityRule] = Field(default_factory=list)


class DetectorThreshold(BaseModel):
    threshold: float


class Condition(BaseModel):
    detector: str
    op: str
    value: float


class VerdictRule(BaseModel):
    verdict: str
    any: list[Condition] | None = None
    all: list[Condition] | None = None
    default: bool = False


class AggregationConfig(BaseModel):
    detectors: dict[str, DetectorThreshold] = Field(default_factory=dict)
    verdicts: list[VerdictRule]


def _resource_path(filename: str) -> resources.abc.Traversable:
    return resources.files("longevity.task_b").joinpath("resources", filename)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        raise ValueError("Aggregation config is empty")
    return data


def load_directionality_config(path: Path | None = None) -> DirectionalityConfig:
    if path is None:
        with resources.as_file(_resource_path("directionality.json")) as resolved:
            data = _load_json(resolved)
    else:
        data = _load_json(path)
    return DirectionalityConfig.model_validate(data)


def load_aggregation_config(path: Path | None = None) -> AggregationConfig:
    if path is None:
        with resources.as_file(_resource_path("aggregation_rules.yaml")) as resolved:
            data = _load_yaml(resolved)
    else:
        data = _load_yaml(path)
    return AggregationConfig.model_validate(data)


def detector_threshold(config: AggregationConfig, name: str) -> float | None:
    entry = config.detectors.get(name)
    if entry is None:
        return None
    return entry.threshold
