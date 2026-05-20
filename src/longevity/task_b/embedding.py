"""Sentence-embedding wrapper for Task B detectors.

Uses ``sentence-transformers`` (``all-MiniLM-L6-v2`` by default) to produce
dense 384-dimensional embeddings that capture semantic meaning, enabling the
Mahalanobis detector to generalize to paraphrased inputs in unfamiliar
vocabulary.

History: the original implementation used TF-IDF, which cannot generalize
beyond trained vocabulary.  Swapped per spec requirement for Mahalanobis
distance on a **sentence-embedding** representation.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model(model_name: str) -> SentenceTransformer:
    """Cache the model so it is loaded only once per process."""
    return SentenceTransformer(model_name)


class EmbeddingModel:
    """Thin wrapper around a ``SentenceTransformer`` model."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def transform(self, text: str) -> np.ndarray:
        """Return a (1, D) dense embedding for *text*."""
        model = _get_model(self._model_name)
        vec = model.encode([text], convert_to_numpy=True)
        return np.asarray(vec)

    def transform_batch(self, texts: list[str]) -> np.ndarray:
        """Return an (N, D) dense embedding matrix for *texts*."""
        model = _get_model(self._model_name)
        vecs = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vecs)
