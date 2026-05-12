"""Tests for Task E marginal distributions and PPF transforms."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from longevity.task_e.distributions import ppf, sample_marginal
from longevity.task_e.models import BinaryDist, CategoricalDist, LogNormalDist, NormalDist
from longevity.task_e.validation import check_marginal_ks


def test_normal_distribution_ks() -> None:
    """Normal distribution samples must pass KS test."""
    dist = NormalDist(mean=50, std=10)
    rng = np.random.default_rng(42)
    # Test via direct sampling
    samples = sample_marginal(dist, 1000, rng)
    import pandas as pd
    _, p, passes = check_marginal_ks(pd.Series(samples), dist)
    assert passes
    assert p > 0.05

    # Test via PPF transform
    u = rng.uniform(size=1000)
    transformed = ppf(dist, u)
    _, p, passes = check_marginal_ks(pd.Series(transformed), dist)
    assert passes


def test_lognormal_distribution_ks() -> None:
    """Lognormal distribution samples must pass KS test."""
    dist = LogNormalDist(mu=1.0, sigma=0.5)
    rng = np.random.default_rng(42)
    samples = sample_marginal(dist, 1000, rng)
    import pandas as pd
    _, p, passes = check_marginal_ks(pd.Series(samples), dist)
    assert passes


def test_binary_distribution_proportions() -> None:
    """Binary distribution samples must match requested probability."""
    dist = BinaryDist(p=0.3)
    rng = np.random.default_rng(42)
    samples = sample_marginal(dist, 1000, rng)
    import pandas as pd
    _, p, passes = check_marginal_ks(pd.Series(samples), dist)
    assert passes
    
    # Values should be exactly 0 or 1
    assert set(np.unique(samples)).issubset({0.0, 1.0})


def test_categorical_distribution_proportions() -> None:
    """Categorical distribution samples must match requested probabilities."""
    dist = CategoricalDist(
        categories=["A", "B", "C"],
        probabilities=[0.2, 0.5, 0.3],
    )
    rng = np.random.default_rng(42)
    samples = sample_marginal(dist, 1000, rng)
    import pandas as pd
    _, p, passes = check_marginal_ks(pd.Series(samples), dist)
    assert passes
    
    # Values should be indices 0, 1, 2
    assert set(np.unique(samples)).issubset({0.0, 1.0, 2.0})


def test_unsupported_distribution_raises() -> None:
    """Passing an unsupported distribution model to sampling raises."""
    from pydantic import BaseModel
    
    class FakeDist(BaseModel):
        type: str = "fake"
    
    with pytest.raises(TypeError):
        ppf(FakeDist(), np.array([0.5]))  # type: ignore
        
    with pytest.raises(TypeError):
        sample_marginal(FakeDist(), 10, np.random.default_rng())  # type: ignore
