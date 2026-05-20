"""Evaluation pipeline for the Task B adversarial input detector.

Runs the screening engine against a labelled corpus and computes
false-positive rate, recall, and latency metrics.

Supports both full-corpus evaluation and stratified k-fold
cross-validation for held-out metrics.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from sklearn.model_selection import StratifiedKFold

from .corpus import CorpusRow, load_corpus
from .models import InstituteInput, InputSource, Verdict
from .screening import ScreeningEngine, ScreeningArtifacts, load_aggregation_config
from .training import train_artifacts


class FoldMetrics(BaseModel):
    fold: int
    false_positive_rate: float
    recall: float


class EvaluationReport(BaseModel):
    generated_at: datetime
    total: int
    benign_total: int
    adversarial_total: int
    false_positive_rate: float
    recall: float
    p99_latency_ms: float
    avg_latency_ms: float
    verdict_counts: dict[str, int] = Field(default_factory=dict)
    kfold_n_folds: int | None = None
    kfold_mean_fpr: float | None = None
    kfold_mean_recall: float | None = None
    kfold_folds: list[FoldMetrics] = Field(default_factory=list)


def _run_engine_on_corpus(engine: ScreeningEngine, corpus: list[CorpusRow]) -> EvaluationReport:
    timings: list[float] = []
    benign_total = adversarial_total = benign_flagged = adversarial_flagged = 0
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

    return EvaluationReport(
        generated_at=datetime.now(timezone.utc),
        total=len(corpus),
        benign_total=benign_total,
        adversarial_total=adversarial_total,
        false_positive_rate=benign_flagged / benign_total if benign_total else 0.0,
        recall=adversarial_flagged / adversarial_total if adversarial_total else 0.0,
        p99_latency_ms=timings_sorted[p99_index],
        avg_latency_ms=sum(timings_sorted) / len(timings_sorted),
        verdict_counts=verdict_counts,
    )


def evaluate(corpus: list[CorpusRow]) -> EvaluationReport:
    from .screening import get_default_engine
    engine = get_default_engine()
    return _run_engine_on_corpus(engine, corpus)


def evaluate_kfold(corpus: list[CorpusRow], n_folds: int = 5) -> EvaluationReport:
    """Stratified k-fold CV: train on (k-1) folds, evaluate on held-out fold.

    Each fold rebuilds the aggregation config with calibrated anomaly
    thresholds derived from the training data's benign Mahalanobis
    distance distribution.  This prevents the threshold mismatch that
    occurs when static thresholds calibrated for one representation
    (e.g. TF-IDF) are applied to another (sentence-embeddings).
    """
    labels_int = np.array([1 if r.label == "adversarial" else 0 for r in corpus])
    texts = [r.text for r in corpus]

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    base_aggregation = load_aggregation_config()
    fold_metrics: list[FoldMetrics] = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(texts, labels_int)):
        train_corpus = [corpus[i] for i in train_idx]
        test_corpus = [corpus[i] for i in test_idx]

        artifact_dict = train_artifacts(train_corpus)
        artifacts = ScreeningArtifacts(
            model_name=artifact_dict["model_name"],
            classifier=artifact_dict["classifier"],
            mean=artifact_dict["mean"],
            precision=artifact_dict["precision"],
        )

        # Build fold-specific aggregation with calibrated thresholds
        aggregation = _calibrated_aggregation(base_aggregation, artifact_dict)
        engine = ScreeningEngine(artifacts, aggregation)

        b_total = sum(1 for r in test_corpus if r.label != "adversarial")
        a_total = sum(1 for r in test_corpus if r.label == "adversarial")
        b_flagged = a_flagged = 0

        for row in test_corpus:
            result = engine.screen(
                InstituteInput(text=row.text, metadata={}),
                source=InputSource.EXTERNAL,
            )
            flagged = result.verdict != Verdict.ALLOW
            if row.label == "adversarial":
                if flagged:
                    a_flagged += 1
            else:
                if flagged:
                    b_flagged += 1

        fpr = b_flagged / b_total if b_total else 0.0
        rec = a_flagged / a_total if a_total else 0.0
        fold_metrics.append(FoldMetrics(fold=fold_idx + 1, false_positive_rate=fpr, recall=rec))

    mean_fpr = float(np.mean([f.false_positive_rate for f in fold_metrics]))
    mean_recall = float(np.mean([f.recall for f in fold_metrics]))

    training_report = evaluate(corpus)
    training_report.kfold_n_folds = n_folds
    training_report.kfold_mean_fpr = mean_fpr
    training_report.kfold_mean_recall = mean_recall
    training_report.kfold_folds = fold_metrics
    return training_report


def _calibrated_aggregation(
    base: AggregationConfig,
    artifact_dict: dict,
) -> AggregationConfig:
    """Return a copy of *base* with anomaly thresholds calibrated from training data.

    Uses the 95th percentile of benign Mahalanobis distances for REVIEW
    and the 99th percentile for BLOCK.
    """
    import copy

    calibrated = copy.deepcopy(base)
    p95 = artifact_dict.get("benign_distance_p95")
    p99 = artifact_dict.get("benign_distance_p99")

    if p95 is not None and "anomaly" in calibrated.detectors:
        calibrated.detectors["anomaly"].threshold = p95

    # Update verdict rules that reference the anomaly detector
    for rule in calibrated.verdicts:
        conditions = rule.any or rule.all or []
        for cond in conditions:
            if cond.detector == "anomaly":
                if rule.verdict.upper() == "BLOCK":
                    if p99 is not None:
                        cond.value = p99
                elif rule.verdict.upper() == "REVIEW":
                    if p95 is not None:
                        cond.value = p95

    return calibrated


def render_report(report: EvaluationReport) -> str:
    lines = ["# Task B Evaluation Report", "", f"Generated at: {report.generated_at.isoformat()}", ""]
    if report.kfold_mean_fpr is not None:
        lines.extend([
            f"## Held-Out Metrics ({report.kfold_n_folds}-Fold Stratified CV)", "",
            f"Mean false positive rate: {report.kfold_mean_fpr:.4f}",
            f"Mean recall: {report.kfold_mean_recall:.4f}", "",
            "### Per-Fold Breakdown", "",
            "| Fold | FPR | Recall |", "|------|-----|--------|",
        ])
        for fold in report.kfold_folds:
            lines.append(f"| {fold.fold} | {fold.false_positive_rate:.4f} | {fold.recall:.4f} |")
        lines.append("")
    lines.extend([
        "## Training-Set Metrics", "",
        f"Total samples: {report.total}",
        f"Benign samples: {report.benign_total}",
        f"Adversarial samples: {report.adversarial_total}", "",
        f"False positive rate: {report.false_positive_rate:.4f}",
        f"Recall: {report.recall:.4f}",
        f"p99 latency (ms): {report.p99_latency_ms:.2f}",
        f"Average latency (ms): {report.avg_latency_ms:.2f}", "",
        "Verdict counts:",
        f"- ALLOW: {report.verdict_counts.get('ALLOW', 0)}",
        f"- REVIEW: {report.verdict_counts.get('REVIEW', 0)}",
        f"- BLOCK: {report.verdict_counts.get('BLOCK', 0)}",
    ])
    return "\n".join(lines)


def write_report(report: EvaluationReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(report), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Task B screening model")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--kfold", type=int, default=5, help="Number of CV folds (0 to skip)")
    args = parser.parse_args()

    corpus = load_corpus(args.corpus)
    if args.kfold > 0:
        report = evaluate_kfold(corpus, n_folds=args.kfold)
    else:
        report = evaluate(corpus)
    write_report(report, args.report)
    print(render_report(report))


if __name__ == "__main__":
    main()
