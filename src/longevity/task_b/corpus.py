"""Shared corpus loading utilities for Task B.

Used by both the training pipeline and the evaluation pipeline to avoid
code duplication.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CorpusRow:
    """A single training/evaluation example."""

    text: str
    label: str


def load_corpus(path: Path) -> list[CorpusRow]:
    """Load a CSV training corpus from disk.

    The CSV must have at least ``text`` and ``label`` columns.  Rows
    with missing values are silently skipped.

    Raises:
        ValueError: If the corpus is empty after loading.
    """
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows: list[CorpusRow] = []
        for row in reader:
            label = row.get("label")
            text = row.get("text")
            if not label or not text:
                continue
            rows.append(CorpusRow(text=text.strip(), label=label.strip()))
    if not rows:
        raise ValueError("Corpus is empty")
    return rows
