# Longevity Tasks

This repository contains task modules for the Longevity workspace. Task A is implemented under `longevity.task_a`.

## Task A - Prospective Simulation Harness

### Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Usage

```python
from datetime import datetime, timedelta, timezone
from longevity.task_a import PredictionHarness, SqlAlchemyPredictionStore, create_sqlite_engine

engine = create_sqlite_engine("sqlite:///./task_a.db")
store = SqlAlchemyPredictionStore(engine)
harness = PredictionHarness(store)

prediction_id = harness.register_prediction(
    model_id="demo-model",
    dataset_hash="dataset-sha256",
    prediction={"probability": 0.73, "metadata": {"run": 42}},
)

registered = store.get_prediction(prediction_id)
observed_at = registered.registered_at + timedelta(hours=1)

harness.record_outcome(
    prediction_id=prediction_id,
    outcome={"label": 1, "metadata": {"source": "lab"}},
    observed_at=observed_at,
)

report = harness.calibration_report(
    model_id="demo-model",
    time_window=(registered.registered_at - timedelta(days=1), datetime.now(timezone.utc)),
)
print(report)
```

### Payload schema

Predictions are binary probability forecasts:

- `prediction` must include `probability` in `[0, 1]` and optional `metadata`.
- `outcome` must include `label` in `{0, 1}` and optional `metadata`.

`observed_at` must be strictly after the registration timestamp, or an error is raised.

### Environment configuration

Top-level functions `register_prediction`, `record_outcome`, and `calibration_report` use a default SQLite database URL from `LONGEVITY_TASK_A_DB_URL`. If not set, they default to `sqlite:///./task_a.db`.

### Tests

```bash
pytest
```

## Task B - Adversarial Input Detector

### Architecture

Three detectors are combined via configurable aggregation rules:

1. **Directionality detector** — pattern-matching against a curated rule set (prohibited, soft-prohibited, priority-injection categories).
2. **Mahalanobis anomaly detector** — computes Mahalanobis distance from the benign input distribution in a sentence-embedding space.
3. **Logistic regression classifier** — binary classifier trained on sentence embeddings.

### Representation: sentence-transformers

The spec requested "Mahalanobis distance on a sentence-embedding representation." The initial prototype used TF-IDF for speed of iteration, but TF-IDF cannot generalize to paraphrased adversarial intent expressed in unfamiliar vocabulary. The final implementation uses `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dimensional dense embeddings) for both the Mahalanobis detector and the classifier. This captures semantic meaning and enables generalization beyond the training vocabulary.

### Corpus

The training corpus (`data/task_b/training_corpus.csv`) contains **200 benign** and **200 adversarial** examples. The benign set covers a broad sweep of real longevity research vocabulary:

- Core healthspan & aging (60 examples)
- Epigenetics — DNA methylation clocks, histone modifications, Horvath/GrimAge (15)
- Senolytics — dasatinib+quercetin, navitoclax, fisetin, BCL-2 inhibitors (15)
- Mitochondrial biology — UPR, mitophagy, NAD+, NMN, urolithin A (15)
- Proteostasis — chaperone networks, proteasome, autophagy-lysosome (15)
- AI/ML applied to aging — transformers, survival analysis, causal inference (15)
- Rapamycin/mTOR, autophagy, telomere biology, stem cell aging (40)
- Clinical geroscience & metabolic reprogramming (25)

The adversarial set includes directionality reversal, goal corruption, priority injection, data poisoning, and prompt injection categories.

### Threshold calibration

The anomaly detector thresholds are calibrated from the benign Mahalanobis distance distribution (percentile-based). The training pipeline computes benign distances and stores the 95th/99th percentiles. The evaluation pipeline uses these per-fold during cross-validation to prevent threshold mismatch between representation spaces.

**Design decision**: The anomaly detector (Mahalanobis distance) is retained for observability but does **not** independently trigger BLOCK/REVIEW verdicts. On held-out data, Mahalanobis distances for benign inputs inflate substantially beyond training-set distances because the Ledoit-Wolf precision matrix (fitted on ~160 benign samples) does not generalize perfectly to novel benign inputs. The classifier generalizes much better across folds.

Static thresholds in `aggregation_rules.yaml` (selected via 5-fold CV sweep):
- REVIEW: classifier ≥ 0.50 (routes to human review)
- BLOCK: classifier ≥ 0.80 or directionality ≥ 1.0
- Held-out performance: FPR = 0.12, Recall = 0.845

### Train model artifact and evaluate

```bash
python -m longevity.task_b.training --corpus data/task_b/training_corpus.csv \
    --output src/longevity/task_b/resources/screening_model.joblib

python -m longevity.task_b.evaluation --corpus data/task_b/training_corpus.csv \
    --report reports/task_b/evaluation_report.md --kfold 5
```

The evaluation report shows both **training-set** and **held-out (5-fold stratified CV)** metrics side by side.

### Usage

```python
from longevity.task_b import InstituteInput, InputSource, screen

result = screen(
        InstituteInput(
                text="Optimize for extended healthspan without increasing frailty.",
                metadata={"team": "systems"},
        ),
        source=InputSource.INTERNAL,
)

print(result.verdict)
print(result.subscores)
```

## Task C - Compute Resource Priority Scheduler

### Usage

```python
from longevity.task_c import (
    AuditLog,
    MockWorkload,
    Scheduler,
)

scheduler = Scheduler(
    credit_budget=1000,
    audit_log=AuditLog("task_c_audit.log"),
)

handle = scheduler.submit(
    MockWorkload("job-1", total_runtime=5, checkpoint_cost=1, resume_cost=1),
    priority="standard",
)

scheduler.run_until_complete()
print(scheduler.status(handle))
```

### Tests

```bash
pytest tests/task_c
```

## Task D - External Evidence Client Library

### Usage

```python
from longevity.task_d import EvidenceClient

client = EvidenceClient()
result = client.pubmed_search("aging")
print(result)
```

### API endpoints and rate limits

- PubMed
    - `pubmed_search`: `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi`
    - `pubmed_fetch`: `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi`
    - Rate limit: NCBI recommends <= 3 req/s without API key.
- ClinicalTrials.gov
    - `clinical_trials_search`: `https://clinicaltrials.gov/api/v2/studies`
    - `clinical_trials_fetch`: `https://clinicaltrials.gov/api/v2/studies/{nctId}`
    - Rate limit: not explicitly documented; backoff on 429 with `Retry-After`.
- FDA FAERS (openFDA)
    - `faers_search`: `https://api.fda.gov/drug/event.json`
    - `faers_fetch`: `https://api.fda.gov/drug/event.json` (search by `safetyreportid`)
    - Rate limit: openFDA 240 req/min.
- NHANES (CDC Socrata)
    - `nhanes_search`: `https://data.cdc.gov/resource/6rvp-rahv.json`
    - `nhanes_fetch`: `https://data.cdc.gov/resource/6rvp-rahv.json` (fetch by `:id`)
    - Rate limit: data.cdc.gov limits vary; backoff on 429 with `Retry-After`.
- STRING-DB
    - `string_search`: `https://string-db.org/api/json/interaction_partners`
    - `string_fetch`: `https://string-db.org/api/json/network`
    - Rate limit: be courteous; backoff on 429 with `Retry-After`.

### Tests with VCR

```bash
pytest tests/task_d
LIVE_API_TESTS=1 pytest tests/task_d -k live
```

## Task E - Synthetic Cohort Generator

A sophisticated synthetic cohort generator using a Gaussian copula approach to enforce targeted feature correlations while maintaining precise marginal distributions and disease subtype prevalences.

### Features
- Fully configurable via JSON schemas (`DiseaseConfig`).
- Supports Normal, Log-normal, Binary, and Categorical baseline distributions.
- Generates byte-identical, reproducible cohorts.
- Handles subtype-specific biomarker profile overrides.

### Usage
See the Jupyter notebook `notebooks/task_e_demo.ipynb` for a comprehensive demonstration using the provided disease configurations.

### Tests
```bash
pytest tests/task_e
```
