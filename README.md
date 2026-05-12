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

### Train model artifact and evaluate

```bash
python -m longevity.task_b.training --corpus data/task_b/training_corpus.csv \
    --output src/longevity/task_b/resources/screening_model.joblib

python -m longevity.task_b.evaluation --corpus data/task_b/training_corpus.csv \
    --report reports/task_b/evaluation_report.md
```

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
