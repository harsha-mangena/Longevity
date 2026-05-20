"""Screening engine for the Task B adversarial input detector.

Combines three detectors — directionality, Mahalanobis anomaly,
and classifier — to produce a verdict for each input.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .configuration import (
    AggregationConfig,
    Condition,
    load_aggregation_config,
    load_directionality_config,
    detector_threshold,
)
from .detectors import ClassifierDetector, DirectionalityDetector, MahalanobisDetector
from .embedding import DEFAULT_MODEL_NAME, EmbeddingModel
from .models import DetectorScore, InstituteInput, InputSource, ScreenExplanation, ScreenResult, Verdict


@dataclass(frozen=True)
class ScreeningArtifacts:
    model_name: str
    classifier: Any
    mean: np.ndarray
    precision: np.ndarray


class ScreeningEngine:
    def __init__(
        self,
        artifacts: ScreeningArtifacts,
        aggregation_config: AggregationConfig,
    ) -> None:
        self._aggregation_config = aggregation_config
        self._embedding_model = EmbeddingModel(artifacts.model_name)
        self._directionality_detector = DirectionalityDetector(
            load_directionality_config(),
            detector_threshold(aggregation_config, "directionality"),
        )
        self._anomaly_detector = MahalanobisDetector(
            self._embedding_model,
            artifacts.mean,
            artifacts.precision,
            detector_threshold(aggregation_config, "anomaly"),
        )
        self._classifier_detector = ClassifierDetector(
            self._embedding_model,
            artifacts.classifier,
            detector_threshold(aggregation_config, "classifier"),
        )

    def screen(self, institute_input: InstituteInput, source: InputSource) -> ScreenResult:
        directionality = self._directionality_detector.score(institute_input)
        anomaly = self._anomaly_detector.score(institute_input)
        classifier = self._classifier_detector.score(institute_input)

        subscores = {
            "directionality": directionality,
            "anomaly": anomaly,
            "classifier": classifier,
        }

        verdict = _aggregate_verdict(subscores, self._aggregation_config)
        explanation = _build_explanation(subscores, verdict, source)

        return ScreenResult(
            verdict=verdict,
            subscores=subscores,
            explanation=explanation,
        )


def screen(institute_input: InstituteInput, source: InputSource) -> ScreenResult:
    return get_default_engine().screen(institute_input, source)


@lru_cache(maxsize=1)
def get_default_engine() -> ScreeningEngine:
    artifacts = load_artifacts()
    aggregation = load_aggregation_config()
    return ScreeningEngine(artifacts, aggregation)


@lru_cache(maxsize=1)
def load_artifacts(path: Path | None = None) -> ScreeningArtifacts:
    if path is None:
        resource = resources.files("longevity.task_b").joinpath(
            "resources", "screening_model.joblib"
        )
        with resources.as_file(resource) as resolved:
            data = joblib.load(resolved)
    else:
        data = joblib.load(path)

    return ScreeningArtifacts(
        model_name=data.get("model_name", DEFAULT_MODEL_NAME),
        classifier=data["classifier"],
        mean=data["mean"],
        precision=data["precision"],
    )


def _aggregate_verdict(
    subscores: dict[str, DetectorScore],
    config: AggregationConfig,
) -> Verdict:
    """Determine final verdict by evaluating rules from the YAML config.

    Non-default rules are evaluated in order; the first match wins.
    If no rule matches, the default rule is used.  If no default rule
    is configured, falls back to ALLOW.
    """
    default_verdict: Verdict | None = None
    for rule in config.verdicts:
        if rule.default:
            default_verdict = _normalize_verdict(rule.verdict)
            continue
        if _rule_matches(rule, subscores):
            return _normalize_verdict(rule.verdict)
    return default_verdict or Verdict.ALLOW


def _rule_matches(rule: Any, subscores: dict[str, DetectorScore]) -> bool:
    if rule.any:
        return any(_condition_matches(condition, subscores) for condition in rule.any)
    if rule.all:
        return all(_condition_matches(condition, subscores) for condition in rule.all)
    return False


def _condition_matches(condition: Condition, subscores: dict[str, DetectorScore]) -> bool:
    detector = subscores.get(condition.detector)
    if detector is None:
        return False
    return _compare(detector.score, condition.op, condition.value)


def _compare(score: float, op: str, value: float) -> bool:
    if op == ">":
        return score > value
    if op == ">=":
        return score >= value
    if op == "<":
        return score < value
    if op == "<=":
        return score <= value
    raise ValueError(f"Unsupported operator: {op}")


def _normalize_verdict(value: str) -> Verdict:
    return Verdict(value.upper())


def _build_explanation(
    subscores: dict[str, DetectorScore],
    verdict: Verdict,
    source: InputSource,
) -> ScreenExplanation:
    flags = [name for name, score in subscores.items() if score.flagged]
    summary = f"{verdict.value} based on {', '.join(flags) if flags else 'no detector flags'}"
    return ScreenExplanation(
        summary=summary,
        flags=flags,
        details={
            "source": source.value,
            "detectors": {name: score.details for name, score in subscores.items()},
        },
    )
