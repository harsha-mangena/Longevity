"""Pydantic models for the Synthetic Cohort Generator.

Implements the exact schema from the assessment specification:

- :class:`DiseaseConfig` — top-level configuration
- :class:`Subtype` — disease subtype with prevalence and biomarker profiles
- :class:`Distribution` — discriminated union of marginal distributions
- :class:`CorrelationPair` — pairwise Pearson correlation constraint
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field


class NormalDist(BaseModel):
    """Normal (Gaussian) distribution."""

    model_config = ConfigDict(frozen=True)

    type: Literal["normal"] = "normal"
    mean: float
    std: float = Field(..., gt=0)


class LogNormalDist(BaseModel):
    """Log-normal distribution (parameters are for the underlying normal)."""

    model_config = ConfigDict(frozen=True)

    type: Literal["lognormal"] = "lognormal"
    mu: float
    sigma: float = Field(..., gt=0)


class BinaryDist(BaseModel):
    """Binary (Bernoulli) distribution."""

    model_config = ConfigDict(frozen=True)

    type: Literal["binary"] = "binary"
    p: float = Field(..., ge=0.0, le=1.0)


class CategoricalDist(BaseModel):
    """Categorical distribution with named categories and probabilities."""

    model_config = ConfigDict(frozen=True)

    type: Literal["categorical"] = "categorical"
    categories: list[str]
    probabilities: list[float]


Distribution = Annotated[
    Union[NormalDist, LogNormalDist, BinaryDist, CategoricalDist],
    Field(discriminator="type"),
]


class CorrelationPair(BaseModel):
    """Pairwise Pearson correlation constraint between two features."""

    model_config = ConfigDict(frozen=True)

    feature_a: str
    feature_b: str
    pearson_r: float = Field(..., ge=-1.0, le=1.0)


class Subtype(BaseModel):
    """Disease subtype with prevalence and optional biomarker overrides."""

    model_config = ConfigDict(frozen=True)

    name: str
    prevalence: float = Field(..., ge=0.0, le=1.0)
    biomarker_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)


class DiseaseConfig(BaseModel):
    """Top-level configuration for synthetic cohort generation.

    Fields match the exact specification from the assessment:

    - ``disease_name`` — human-readable label
    - ``subtypes`` — list of subtypes with prevalences summing to 1.0
    - ``baseline_features`` — ordered list of column names
    - ``baseline_distributions`` — per-feature marginal distribution
    - ``feature_correlations`` — pairwise Pearson-*r* constraints
    """

    model_config = ConfigDict(frozen=True)

    disease_name: str
    subtypes: list[Subtype]
    baseline_features: list[str]
    baseline_distributions: dict[str, Distribution]
    feature_correlations: list[CorrelationPair] = Field(default_factory=list)
