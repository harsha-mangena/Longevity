"""Statistical validation utilities for synthetic cohort quality.

Provides helper functions to verify that a generated cohort matches
the disease configuration within the specified tolerances:

- Marginal distributions: KS-test (p > 0.05)
- Pearson correlations: within ±0.05
- Subtype proportions: within ±2 percentage points
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .models import (
    BinaryDist,
    CategoricalDist,
    DiseaseConfig,
    Distribution,
    LogNormalDist,
    NormalDist,
)


def check_marginal_ks(
    series: pd.Series,
    dist: Distribution,
    alpha: float = 0.05,
) -> tuple[float, float, bool]:
    """Run a one-sample KS test against the specified distribution.

    Returns:
        Tuple of ``(statistic, p_value, passes)`` where ``passes`` is
        ``True`` when ``p_value > alpha``.
    """
    values = series.dropna().values

    if isinstance(dist, NormalDist):
        stat, p = stats.kstest(values, "norm", args=(dist.mean, dist.std))
    elif isinstance(dist, LogNormalDist):
        stat, p = stats.kstest(
            values, "lognorm", args=(dist.sigma, 0, np.exp(dist.mu))
        )
    elif isinstance(dist, BinaryDist):
        # For binary, check proportion instead of KS
        observed_p = values.mean()
        # Use a binomial test
        n = len(values)
        result = stats.binomtest(int(values.sum()), n, dist.p)
        return 0.0, result.pvalue, result.pvalue > alpha
    elif isinstance(dist, CategoricalDist):
        # For categorical, use chi-squared goodness of fit
        observed = np.bincount(values.astype(int), minlength=len(dist.categories))
        expected = np.array(dist.probabilities) * len(values)
        if np.any(expected == 0):
            return 0.0, 1.0, True
        stat, p = stats.chisquare(observed, expected)
        return float(stat), float(p), p > alpha
    else:
        raise TypeError(f"Unsupported distribution: {type(dist)}")

    return float(stat), float(p), p > alpha


def check_correlation(
    df: pd.DataFrame,
    feature_a: str,
    feature_b: str,
    expected_r: float,
    tolerance: float = 0.05,
) -> tuple[float, float, bool]:
    """Check that the Pearson correlation matches within tolerance.

    Returns:
        Tuple of ``(observed_r, error, passes)`` where ``passes`` is
        ``True`` when ``|observed_r - expected_r| <= tolerance``.
    """
    observed_r = float(df[feature_a].corr(df[feature_b]))
    error = abs(observed_r - expected_r)
    return observed_r, error, error <= tolerance


def check_subtype_proportions(
    df: pd.DataFrame,
    config: DiseaseConfig,
    tolerance_pp: float = 2.0,
) -> list[tuple[str, float, float, bool]]:
    """Check that subtype proportions match config within tolerance.

    Parameters:
        df: Generated cohort DataFrame with a ``subtype`` column.
        config: Disease configuration.
        tolerance_pp: Maximum allowed deviation in percentage points.

    Returns:
        List of ``(subtype_name, expected_pct, observed_pct, passes)``
        tuples.
    """
    n = len(df)
    results: list[tuple[str, float, float, bool]] = []
    for subtype in config.subtypes:
        observed_count = int((df["subtype"] == subtype.name).sum())
        observed_pct = (observed_count / n) * 100
        expected_pct = subtype.prevalence * 100
        deviation = abs(observed_pct - expected_pct)
        results.append((subtype.name, expected_pct, observed_pct, deviation <= tolerance_pp))
    return results
