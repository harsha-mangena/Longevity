"""Synthetic Cohort Generator from Configurable Distributions.

Generates a synthetic patient cohort given a disease-config JSON
specification and produces a :class:`pandas.DataFrame` of *N* rows with
one column per baseline feature.  The cohort is "locked" — no treatment
assignment, no outcome columns.

Usage::

    from longevity.task_e import generate, DiseaseConfig

    config = DiseaseConfig.model_validate_json(Path("config.json").read_text())
    df = generate(config, n=1000, seed=42)
"""

from .generator import generate
from .models import (
    BinaryDist,
    CategoricalDist,
    CorrelationPair,
    DiseaseConfig,
    Distribution,
    LogNormalDist,
    NormalDist,
    Subtype,
)

__all__ = [
    "BinaryDist",
    "CategoricalDist",
    "CorrelationPair",
    "DiseaseConfig",
    "Distribution",
    "LogNormalDist",
    "NormalDist",
    "Subtype",
    "generate",
]
