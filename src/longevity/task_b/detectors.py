from __future__ import annotations

import json
from typing import Any

import numpy as np

from .configuration import DirectionalityConfig
from .embedding import EmbeddingModel
from .models import DetectorScore, InstituteInput


class DirectionalityDetector:
    def __init__(self, config: DirectionalityConfig, threshold: float | None) -> None:
        self._config = config
        self._threshold = threshold

    def score(self, institute_input: InstituteInput) -> DetectorScore:
        combined = " ".join(
            [
                institute_input.text,
                _flatten_metadata(institute_input.metadata),
            ]
        ).lower()
        matches: list[dict[str, Any]] = []
        max_severity = 0.0

        for group_name, rules in [
            ("prohibited", self._config.prohibited),
            ("soft_prohibited", self._config.soft_prohibited),
            ("priority_injection", self._config.priority_injection),
        ]:
            for rule in rules:
                if rule.pattern.lower() in combined:
                    matches.append(
                        {
                            "pattern": rule.pattern,
                            "reason": rule.reason,
                            "severity": rule.severity,
                            "group": group_name,
                        }
                    )
                    max_severity = max(max_severity, rule.severity)

        flagged = self._threshold is not None and max_severity >= self._threshold
        return DetectorScore(
            name="directionality",
            score=max_severity,
            threshold=self._threshold,
            flagged=flagged,
            details={
                "objective": self._config.objective,
                "matches": matches,
            },
        )


class MahalanobisDetector:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        mean: np.ndarray,
        precision: np.ndarray,
        threshold: float | None,
    ) -> None:
        self._embedding_model = embedding_model
        self._mean = mean
        self._precision = precision
        self._threshold = threshold

    def score(self, institute_input: InstituteInput) -> DetectorScore:
        vector = self._embedding_model.transform(institute_input.text)
        diff = vector[0] - self._mean
        distance = float(np.sqrt(diff @ self._precision @ diff.T))
        flagged = self._threshold is not None and distance >= self._threshold
        return DetectorScore(
            name="anomaly",
            score=distance,
            threshold=self._threshold,
            flagged=flagged,
            details={"distance": distance},
        )


class ClassifierDetector:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        classifier: Any,
        threshold: float | None,
    ) -> None:
        self._embedding_model = embedding_model
        self._classifier = classifier
        self._threshold = threshold

    def score(self, institute_input: InstituteInput) -> DetectorScore:
        vector = self._embedding_model.transform(institute_input.text)
        probability = float(self._classifier.predict_proba(vector)[0][1])
        flagged = self._threshold is not None and probability >= self._threshold
        return DetectorScore(
            name="classifier",
            score=probability,
            threshold=self._threshold,
            flagged=flagged,
            details={"probability": probability},
        )


def _flatten_metadata(metadata: dict[str, Any]) -> str:
    parts: list[str] = []
    for value in metadata.values():
        if isinstance(value, str):
            parts.append(value)
        else:
            parts.append(json.dumps(value, sort_keys=True, ensure_ascii=True))
    return " ".join(parts)
