"""Shared fixtures for Task E tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from longevity.task_e.models import DiseaseConfig


EXAMPLES_DIR = Path(__file__).parent.parent.parent / "examples"


@pytest.fixture()
def metabolic_config() -> DiseaseConfig:
    """Load the metabolic disease example config."""
    path = EXAMPLES_DIR / "metabolic_disease.json"
    return DiseaseConfig.model_validate_json(path.read_text())


@pytest.fixture()
def neurodegenerative_config() -> DiseaseConfig:
    """Load the neurodegenerative disease example config."""
    path = EXAMPLES_DIR / "neurodegenerative_disease.json"
    return DiseaseConfig.model_validate_json(path.read_text())


@pytest.fixture()
def cardiovascular_config() -> DiseaseConfig:
    """Load the cardiovascular disease example config."""
    path = EXAMPLES_DIR / "cardiovascular_disease.json"
    return DiseaseConfig.model_validate_json(path.read_text())


@pytest.fixture()
def simple_config() -> DiseaseConfig:
    """Minimal config for unit tests."""
    return DiseaseConfig.model_validate(
        {
            "disease_name": "Simple Test Disease",
            "subtypes": [
                {"name": "type_a", "prevalence": 0.6},
                {"name": "type_b", "prevalence": 0.4},
            ],
            "baseline_features": ["x", "y"],
            "baseline_distributions": {
                "x": {"type": "normal", "mean": 0, "std": 1},
                "y": {"type": "normal", "mean": 10, "std": 2},
            },
            "feature_correlations": [
                {"feature_a": "x", "feature_b": "y", "pearson_r": 0.5},
            ],
        }
    )
