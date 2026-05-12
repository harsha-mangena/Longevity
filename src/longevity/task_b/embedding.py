from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class EmbeddingModel:
    def __init__(self, vectorizer: TfidfVectorizer) -> None:
        self._vectorizer = vectorizer

    def transform(self, text: str) -> np.ndarray:
        return self._vectorizer.transform([text]).toarray()
