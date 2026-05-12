"""Core synthetic cohort generator.

Implements the ``generate(config, n, seed)`` function that produces a
:class:`pandas.DataFrame` of *n* synthetic patients using a Gaussian
copula approach:

1. Assign subtypes via multinomial sampling.
2. Build a correlation matrix from ``feature_correlations``.
3. Cholesky-decompose the correlation matrix.
4. Generate correlated standard normals: ``L @ Z``.
5. Transform to uniform via Φ (standard normal CDF).
6. Transform uniform to target marginals via inverse CDF (PPF).
7. Assemble into a DataFrame.

Reproducibility guarantee: same ``(config, n, seed)`` always produces a
byte-identical DataFrame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .distributions import ppf, sample_marginal
from .models import DiseaseConfig


def generate(config: DiseaseConfig, n: int, seed: int) -> pd.DataFrame:
    """Generate a synthetic patient cohort.

    Parameters:
        config: Disease configuration specifying distributions,
            correlations, and subtypes.
        n: Number of patients (rows) to generate.
        seed: Random seed for full reproducibility.

    Returns:
        A DataFrame with one column per baseline feature plus a
        ``subtype`` column.  The cohort is "locked" — no treatment
        or outcome columns are included.
    """
    if n <= 0:
        raise ValueError("n must be positive")

    rng = np.random.default_rng(seed)

    # --- Step 1: Assign subtypes ---
    subtype_names = [s.name for s in config.subtypes]
    subtype_probs = np.array([s.prevalence for s in config.subtypes], dtype=float)
    # Normalize to handle floating-point rounding
    subtype_probs = subtype_probs / subtype_probs.sum()
    subtype_indices = rng.choice(len(subtype_names), size=n, p=subtype_probs)
    subtype_labels = [subtype_names[i] for i in subtype_indices]

    # --- Step 2: Identify features participating in correlation ---
    features = config.baseline_features
    n_features = len(features)
    feature_index = {name: i for i, name in enumerate(features)}

    # --- Step 3: Build correlation matrix ---
    corr_matrix = np.eye(n_features)
    for pair in config.feature_correlations:
        i = feature_index.get(pair.feature_a)
        j = feature_index.get(pair.feature_b)
        if i is not None and j is not None:
            corr_matrix[i, j] = pair.pearson_r
            corr_matrix[j, i] = pair.pearson_r

    # --- Step 4: Cholesky decomposition ---
    # Ensure positive-definiteness by nearest-PD correction if needed
    corr_matrix = _nearest_positive_definite(corr_matrix)
    cholesky_lower = np.linalg.cholesky(corr_matrix)

    # --- Step 5: Generate correlated standard normals ---
    z = rng.standard_normal(size=(n, n_features))
    correlated_normals = z @ cholesky_lower.T

    # --- Step 6: Transform to uniform via Φ ---
    uniform = stats.norm.cdf(correlated_normals)

    # --- Step 7: Transform to target marginals ---
    data: dict[str, np.ndarray] = {}
    for feat_idx, feature_name in enumerate(features):
        dist = config.baseline_distributions.get(feature_name)
        if dist is None:
            raise ValueError(
                f"No distribution specified for feature '{feature_name}'"
            )
        data[feature_name] = ppf(dist, uniform[:, feat_idx])

    # --- Step 8: Apply subtype-specific biomarker overrides ---
    data = _apply_subtype_overrides(config, data, subtype_indices, uniform, features)

    # --- Assemble DataFrame ---
    df = pd.DataFrame(data, columns=features)
    df["subtype"] = subtype_labels
    return df


def _apply_subtype_overrides(
    config: DiseaseConfig,
    data: dict[str, np.ndarray],
    subtype_indices: np.ndarray,
    uniform: np.ndarray,
    features: list[str],
) -> dict[str, np.ndarray]:
    """Apply per-subtype biomarker profile overrides.

    For each subtype that defines biomarker_profiles, the specified
    features are re-sampled from the overridden distribution parameters
    for patients assigned to that subtype.  Crucially, we apply the PPF
    to the *existing* uniform samples from the copula to preserve the
    correlation structure.
    """
    for sub_idx, subtype in enumerate(config.subtypes):
        if not subtype.biomarker_profiles:
            continue
        mask = subtype_indices == sub_idx
        n_sub = int(mask.sum())
        if n_sub == 0:
            continue
        for feature_name, overrides in subtype.biomarker_profiles.items():
            if feature_name not in data:
                continue
            base_dist = config.baseline_distributions.get(feature_name)
            if base_dist is None:
                continue
            # Create a modified distribution with overridden parameters
            override_params = base_dist.model_dump()
            override_params.update(overrides)
            from .models import (
                BinaryDist,
                CategoricalDist,
                LogNormalDist,
                NormalDist,
            )

            dist_type = override_params.get("type")
            if dist_type == "normal":
                override_dist = NormalDist(**override_params)
            elif dist_type == "lognormal":
                override_dist = LogNormalDist(**override_params)
            elif dist_type == "binary":
                override_dist = BinaryDist(**override_params)
            elif dist_type == "categorical":
                override_dist = CategoricalDist(**override_params)
            else:
                continue

            feat_idx = features.index(feature_name)
            u_sub = uniform[mask, feat_idx]
            overridden = ppf(override_dist, u_sub)
            data[feature_name][mask] = overridden

    return data


def _nearest_positive_definite(matrix: np.ndarray) -> np.ndarray:
    """Compute the nearest symmetric positive-definite matrix.

    Uses the method of Higham (2002).  If the matrix is already PD,
    returns it unchanged.
    """
    # Check if already PD
    try:
        np.linalg.cholesky(matrix)
        return matrix
    except np.linalg.LinAlgError:
        pass

    # Symmetrize
    sym = (matrix + matrix.T) / 2.0

    # Eigenvalue decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(sym)

    # Clamp negative eigenvalues to a small positive value
    eigenvalues = np.maximum(eigenvalues, 1e-10)

    # Reconstruct
    result = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

    # Symmetrize again
    result = (result + result.T) / 2.0

    # Ensure unit diagonal (correlation matrix)
    d = np.sqrt(np.diag(result))
    result = result / np.outer(d, d)

    return result
