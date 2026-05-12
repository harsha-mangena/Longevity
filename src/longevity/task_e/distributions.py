"""Marginal distribution sampling via inverse-CDF transform.

Each supported distribution type provides two operations:

1. **ppf** — percent-point function (inverse CDF) that maps uniform
   samples from the Gaussian copula to the target marginal.
2. **sample_marginal** — direct sampling (used as a fallback for
   categorical features that don't participate in the copula).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .models import BinaryDist, CategoricalDist, Distribution, LogNormalDist, NormalDist


def ppf(dist: Distribution, u: np.ndarray) -> np.ndarray:
    """Apply the inverse CDF of *dist* to uniform samples *u*.

    This is the core transform in the Gaussian-copula pipeline: correlated
    standard normals are mapped through Φ (normal CDF) to get uniform
    samples, which are then mapped through the target marginal's inverse
    CDF to get correlated samples from the target distribution.

    Parameters:
        dist: The target marginal distribution specification.
        u: Array of values in [0, 1] (uniform quantiles).

    Returns:
        Array of samples from the target marginal.
    """
    if isinstance(dist, NormalDist):
        return stats.norm.ppf(u, loc=dist.mean, scale=dist.std)

    if isinstance(dist, LogNormalDist):
        return stats.lognorm.ppf(u, s=dist.sigma, scale=np.exp(dist.mu))

    if isinstance(dist, BinaryDist):
        return (u < dist.p).astype(float)

    if isinstance(dist, CategoricalDist):
        return _categorical_ppf(dist, u)

    raise TypeError(f"Unsupported distribution type: {type(dist)}")


def sample_marginal(
    dist: Distribution, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Directly sample *n* values from *dist* (no copula involvement).

    Used for features that don't participate in the correlation structure.

    Parameters:
        dist: The target distribution specification.
        n: Number of samples.
        rng: NumPy random generator for reproducibility.

    Returns:
        Array of shape ``(n,)`` with samples from *dist*.
    """
    if isinstance(dist, NormalDist):
        return rng.normal(loc=dist.mean, scale=dist.std, size=n)

    if isinstance(dist, LogNormalDist):
        return rng.lognormal(mean=dist.mu, sigma=dist.sigma, size=n)

    if isinstance(dist, BinaryDist):
        return rng.binomial(1, dist.p, size=n).astype(float)

    if isinstance(dist, CategoricalDist):
        indices = rng.choice(len(dist.categories), size=n, p=dist.probabilities)
        return indices.astype(float)

    raise TypeError(f"Unsupported distribution type: {type(dist)}")


def _categorical_ppf(dist: CategoricalDist, u: np.ndarray) -> np.ndarray:
    """Map uniform samples to categorical indices via cumulative probabilities."""
    cumulative = np.cumsum(dist.probabilities)
    result = np.zeros_like(u, dtype=float)
    for i, threshold in enumerate(cumulative):
        result[u > threshold] = float(i + 1)
    return result
