"""Training pipeline for the Task B adversarial input detector.

Trains a logistic regression classifier on sentence embeddings and fits
a Ledoit-Wolf covariance estimator on the benign-input embeddings for
the Mahalanobis anomaly detector.

History: the original pipeline used TF-IDF.  Swapped to sentence-transformers
per spec requirement.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression

from .corpus import CorpusRow, load_corpus
from .embedding import DEFAULT_MODEL_NAME, EmbeddingModel


def train_artifacts(corpus: Iterable[CorpusRow], model_name: str = DEFAULT_MODEL_NAME) -> dict:
    """Train all screening artifacts on *corpus*.

    Returns a dict ready to be serialized with ``joblib.dump``.
    """
    rows = list(corpus)
    texts = [row.text for row in rows]
    labels = np.array([1 if row.label == "adversarial" else 0 for row in rows])

    embedding_model = EmbeddingModel(model_name)
    features = embedding_model.transform_batch(texts)

    classifier = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        class_weight="balanced",
    )
    classifier.fit(features, labels)

    benign_features = features[labels == 0]
    if benign_features.size == 0:
        raise ValueError("Benign corpus is empty")

    mean = np.mean(benign_features, axis=0)
    covariance = LedoitWolf().fit(benign_features)
    precision = covariance.precision_

    # Compute Mahalanobis distances for benign samples to calibrate thresholds.
    # With sentence-embeddings the distance scale is very different from TF-IDF;
    # percentile-based calibration prevents the anomaly detector from flagging
    # everything novel as adversarial.
    benign_dists = _mahalanobis_distances(benign_features, mean, precision)
    p95 = float(np.percentile(benign_dists, 95))
    p99 = float(np.percentile(benign_dists, 99))

    return {
        "model_name": model_name,
        "classifier": classifier,
        "mean": mean,
        "precision": precision,
        "benign_distance_p95": p95,
        "benign_distance_p99": p99,
    }


def _mahalanobis_distances(
    features: np.ndarray, mean: np.ndarray, precision: np.ndarray
) -> np.ndarray:
    """Compute Mahalanobis distance for each row in *features*."""
    diff = features - mean
    # (N, D) @ (D, D) -> (N, D), then element-wise multiply and sum
    return np.sqrt(np.sum(diff @ precision * diff, axis=1))


def train_and_save(corpus_path: Path, output_path: Path) -> None:
    corpus = load_corpus(corpus_path)
    artifacts = train_artifacts(corpus)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Task B screening model")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train_and_save(args.corpus, args.output)


if __name__ == "__main__":
    main()
