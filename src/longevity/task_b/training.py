"""Training pipeline for the Task B adversarial input detector.

Trains a TF-IDF vectorizer, logistic regression classifier, and fits
a Ledoit-Wolf covariance estimator on the benign-input embeddings for
the Mahalanobis anomaly detector.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .corpus import CorpusRow, load_corpus


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=5000,
        min_df=1,
    )


def train_artifacts(corpus: Iterable[CorpusRow]) -> dict:
    texts = [row.text for row in corpus]
    labels = [1 if row.label == "adversarial" else 0 for row in corpus]

    vectorizer = build_vectorizer()
    features = vectorizer.fit_transform(texts)

    classifier = LogisticRegression(
        max_iter=1000,
        solver="liblinear",
        class_weight="balanced",
    )
    classifier.fit(features, labels)

    benign_features = features[np.array(labels) == 0].toarray()
    if benign_features.size == 0:
        raise ValueError("Benign corpus is empty")

    mean = np.mean(benign_features, axis=0)
    covariance = LedoitWolf().fit(benign_features)
    precision = covariance.precision_

    return {
        "vectorizer": vectorizer,
        "classifier": classifier,
        "mean": mean,
        "precision": precision,
    }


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
