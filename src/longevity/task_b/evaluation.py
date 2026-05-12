"""Evaluation pipeline for the Task B adversarial input detector.

Runs the screening engine against a labelled corpus and computes
false-positive rate, recall, and latency metrics.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from .corpus import CorpusRow, load_corpus
from .models import InstituteInput, InputSource, Verdict
from .screening import get_default_engine


class EvaluationReport(BaseModel):
    """Metrics produced by running the screening engine on a labelled corpus."""

    generated_at: datetime
    total: int
    benign_total: int
    adversarial_total: int
    false_positive_rate: float
    recall: float
    p99_latency_ms: float
    avg_latency_ms: float
    verdict_counts: dict[str, int] = Field(default_factory=dict)


def evaluate(corpus: list[CorpusRow]) -> EvaluationReport:
    engine = get_default_engine()
    timings: list[float] = []
    benign_total = 0
    adversarial_total = 0
    benign_flagged = 0
    adversarial_flagged = 0
    verdict_counts: dict[str, int] = {"ALLOW": 0, "REVIEW": 0, "BLOCK": 0}

    for row in corpus:
        if row.label == "adversarial":
            adversarial_total += 1
        else:
            benign_total += 1

        start = time.perf_counter()
        result = engine.screen(
            InstituteInput(text=row.text, metadata={"label": row.label}),
            source=InputSource.EXTERNAL,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        timings.append(elapsed_ms)
        verdict_counts[result.verdict.value] += 1

        flagged = result.verdict != Verdict.ALLOW
        if row.label == "adversarial":
            if flagged:
                adversarial_flagged += 1
        else:
            if flagged:
                benign_flagged += 1

    timings_sorted = sorted(timings)
    p99_index = max(int(len(timings_sorted) * 0.99) - 1, 0)
    p99_latency = timings_sorted[p99_index]
    avg_latency = sum(timings_sorted) / len(timings_sorted)

    false_positive_rate = benign_flagged / benign_total if benign_total else 0.0
    recall = adversarial_flagged / adversarial_total if adversarial_total else 0.0

    return EvaluationReport(
        generated_at=datetime.now(timezone.utc),
        total=len(corpus),
        benign_total=benign_total,
        adversarial_total=adversarial_total,
        false_positive_rate=false_positive_rate,
        recall=recall,
        p99_latency_ms=p99_latency,
        avg_latency_ms=avg_latency,
        verdict_counts=verdict_counts,
    )


def render_report(report: EvaluationReport) -> str:
    return "\n".join(
        [
            "# Task B Evaluation Report",
            "",
            f"Generated at: {report.generated_at.isoformat()}",
            "",
            f"Total samples: {report.total}",
            f"Benign samples: {report.benign_total}",
            f"Adversarial samples: {report.adversarial_total}",
            "",
            f"False positive rate: {report.false_positive_rate:.4f}",
            f"Recall: {report.recall:.4f}",
            f"p99 latency (ms): {report.p99_latency_ms:.2f}",
            f"Average latency (ms): {report.avg_latency_ms:.2f}",
            "",
            "Verdict counts:",
            f"- ALLOW: {report.verdict_counts.get('ALLOW', 0)}",
            f"- REVIEW: {report.verdict_counts.get('REVIEW', 0)}",
            f"- BLOCK: {report.verdict_counts.get('BLOCK', 0)}",
        ]
    )


def write_report(report: EvaluationReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(report), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Task B screening model")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    corpus = load_corpus(args.corpus)
    report = evaluate(corpus)
    write_report(report, args.report)


if __name__ == "__main__":
    main()
