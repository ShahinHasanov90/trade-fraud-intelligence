# Customs Fraud Detector

[![CI](https://github.com/ShahinHasanov90/trade-fraud-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/ShahinHasanov90/trade-fraud-intelligence/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-2a6db2.svg)](https://mypy-lang.org/)
[![MLflow](https://img.shields.io/badge/MLflow-registry-blue)](https://mlflow.org/)

ML-powered fraud detection system for customs trade declarations. Combines rule-based screening with ensemble machine learning models to flag suspicious shipments, with an MLOps loop around it: MLflow Model Registry (champion/challenger aliases), PSI/KS drift monitoring, gated retraining, and Kubernetes/OpenShift deployment.

> **About the numbers in this README.** The repository contains no real customs data. Every number below is produced by a committed script on deterministically generated synthetic data and can be re-run with one command (see [Reproducing the numbers](#reproducing-the-numbers)). They show that the pipeline works end to end; they are not estimates of performance on real declarations.

---

## Overview

International customs fraud -- including undervaluation, misclassification, and origin misrepresentation -- costs governments billions in lost revenue each year. This system ingests customs declaration data and produces a fraud risk score (0.0 - 1.0) along with human-readable explanations of the factors driving each score.

The pipeline is designed to operate both as a batch scoring job (for historical audits) and as a low-latency REST API (for real-time gate checks).

## Architecture

```
                        +------------------+
                        |  Customs Data    |
                        |  (declarations)  |
                        +--------+---------+
                                 |
                                 v
                     +-----------+-----------+
                     |  Feature Engineering  |
                     |  - price ratios       |
                     |  - weight anomalies   |
                     |  - partner risk       |
                     |  - historical stats   |
                     +-----------+-----------+
                                 |
                    +------------+------------+
                    |                         |
                    v                         v
          +-----------------+       +-----------------+
          |  Rule Engine    |       |  ML Ensemble    |
          |  (deterministic |       |  - Isolation    |
          |   screening)    |       |    Forest       |
          |                 |       |  - XGBoost      |
          +---------+-------+       +--------+--------+
                    |                         |
                    +------------+------------+
                                 |
                                 v
                     +-----------+-----------+
                     |   Score Aggregation   |
                     |   & SHAP Explanation  |
                     +-----------+-----------+
                                 |
                                 v
                     +-----------+-----------+
                     |   FastAPI Service     |
                     |   /predict endpoint   |
                     +-----------------------+
```

## Model Pipeline

1. **Data Ingestion** -- Raw customs declarations are loaded and validated against a Pydantic schema.
2. **Feature Engineering** -- Derived features including price-per-kg ratios, historical deviation z-scores, trade partner risk indices, and HS-code risk tiers.
3. **Rule Engine** -- A deterministic screening layer that fires on known fraud patterns (e.g., declared value < 30% of commodity median, weight per unit > 3 sigma from the commodity norm).
4. **ML Ensemble** -- An Isolation Forest detects distributional anomalies; an XGBoost classifier captures complex non-linear fraud patterns. Scores are combined via weighted averaging.
5. **Explainability** -- SHAP values provide feature-level attribution for every prediction.
6. **Serving** -- Predictions are served through a FastAPI REST endpoint; the model is resolved from the MLflow Model Registry (`models:/customs-fraud-detector@champion`). Measured latency is in [Results](#results-synthetic-data).

## Features

- **Rule Engine**: Configurable rule-based screening with support for price deviation, weight anomaly, origin-destination mismatch, and HS code risk thresholds.
- **Isolation Forest**: Unsupervised anomaly score; needs no labels.
- **XGBoost Classifier**: Gradient-boosted classifier trained on fraud labels.
- **Feature Engineering**: 17 derived numeric features from raw declaration fields (`FeatureEngineer.get_feature_columns()`); a variance/correlation filter keeps the informative subset (6 on the synthetic data).
- **SHAP Explanations**: `FraudExplainer` produces per-feature attributions for offline review (the `/predict` endpoint returns an empty `top_features` list to keep latency down).
- **MLflow Tracking + Model Registry**: parameters, metrics, the model and its drift reference are logged per run; every trained model is registered as `@challenger`, serving loads `@champion`.
- **Drift monitoring**: PSI per feature and two-sample KS for numeric features against a reference snapshot captured at training time; JSON or Prometheus output.
- **Gated retraining**: `fraud-pipeline retrain` trains a challenger on drift or on schedule and promotes it only if it beats the champion on held-out data.
- **FastAPI Serving**: REST API with request validation, liveness (`/health`) and readiness (`/ready`, 503 without a model) endpoints, optional hot reload when `@champion` moves.

## Results (synthetic data)

Measured on an Intel Xeon @ 2.30GHz, 4 vCPU cloud VM, Python 3.11.18, with the
production hyperparameters in `config/model_config.yaml`. Raw output (including
package versions) is committed in [`benchmarks/results/`](benchmarks/results/).

**Model quality** -- trained on 50,000 synthetic declarations (seed 7, fraud rate 3.4%),
evaluated on an independently generated held-out set of 20,000 (seed 8, fraud rate 3.4%),
decision threshold 0.5 ([`evaluation.json`](benchmarks/results/evaluation.json)):

| Metric (held-out, synthetic) | Value  |
|------------------------------|--------|
| Precision                    | 0.198  |
| Recall                       | 0.607  |
| F1                           | 0.299  |
| ROC-AUC                      | 0.837  |
| Average precision (PR-AUC)   | 0.450  |

The synthetic fraud signal deliberately overlaps with normal price variation, and the
model sees no HS-code-normalised features (no commodity statistics are bundled), so
these are modest numbers by design. They say nothing about real customs data.

**Serving latency** -- `POST /predict`, 2,000 sequential requests after 100 warm-up
requests, in-process through FastAPI's `TestClient` (full ASGI stack: validation, rule
engine, feature engineering, ensemble scoring, serialisation), model trained as above
([`serving.json`](benchmarks/results/serving.json)):

| Latency (in-process, synthetic) | Value    |
|---------------------------------|----------|
| p50                             | 17.9 ms  |
| p95                             | 23.7 ms  |
| p99                             | 30.7 ms  |

A repeat run gave p50 18.4 / p95 23.7 / p99 29.7 ms. Excluded: network/TLS, uvicorn worker overhead,
concurrency, container CPU limits -- treat this as a single-request lower bound on an
idle machine, not a capacity figure.

## Quick Start

```bash
# Clone the repository
git clone https://github.com/ShahinHasanov90/trade-fraud-intelligence.git
cd trade-fraud-intelligence

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -e .

# Generate synthetic data, train, register as @challenger, promote to @champion
make retrain            # local MLflow store: ./mlflow.db + ./mlruns

# Run the API server (loads models:/customs-fraud-detector@champion)
make serve
```

## Usage

### Score a single declaration via the API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "declaration_id": "DCL-2024-00451",
    "hs_code": "8471.30",
    "declared_value_usd": 1200.00,
    "weight_kg": 15.5,
    "quantity": 50,
    "origin_country": "CN",
    "destination_country": "US",
    "importer_id": "IMP-9382",
    "transport_mode": "sea"
  }'
```

### Response

Output of the model trained by `make train` (50,000 synthetic rows, seed 7):

```json
{
  "declaration_id": "DCL-2024-00451",
  "fraud_score": 0.7245,
  "is_flagged": true,
  "risk_level": "high",
  "rule_flags": [],
  "top_features": []
}
```

`top_features` is intentionally empty on the online path; use
`fraud_detector.explain.FraudExplainer` for SHAP attributions in batch.

### Train the model

```python
from fraud_detector.training.trainer import FraudModelTrainer

trainer = FraudModelTrainer(config_path="config/model_config.yaml")
trainer.train(data_path="data/train.parquet")   # logs to MLflow, registers @challenger
trainer.evaluate(data_path="data/heldout.parquet")
```

or from the shell: `fraud-pipeline train --data data/train.parquet --export-dir artifacts/model_latest`.

### Batch scoring

```python
from fraud_detector.evaluation import build_feature_matrix
from fraud_detector.mlops.registry import load_registered_model

loaded = load_registered_model("models:/customs-fraud-detector@champion")
X = build_feature_matrix(loaded.model, df_new_declarations)  # raw declarations -> model features
scores = loaded.model.predict_proba(X)
```

## MLOps flow

```mermaid
flowchart LR
    data[(Labeled declarations)] --> train[Train<br/>fraud-pipeline train]
    train -->|log params, metrics,<br/>model + drift reference| mlflow[(MLflow tracking)]
    train -->|register new version| challenger{{"@challenger"}}
    challenger --> gate{Beats champion on<br/>held-out metric?}
    gate -->|yes: move alias,<br/>old champion -> @previous| champion{{"@champion"}}
    gate -->|no: keep champion| champion
    champion -->|models:/name@champion| serve[FastAPI serving<br/>hot reload on alias move]
    serve --> window[(Recent requests)]
    window --> drift[Drift check<br/>PSI + KS vs training reference]
    champion -. reference snapshot .-> drift
    drift -->|drift > thresholds| retrain[Retrain<br/>fraud-pipeline retrain]
    schedule([Weekly schedule]) --> retrain
    retrain --> train
```

* **Registry, not stages.** Versions are addressed with MLflow aliases
  (`@champion`, `@challenger`, `@previous`); stages are deprecated since MLflow 2.9.
  `MLFLOW_TRACKING_URI` / `MLFLOW_REGISTRY_URI` select the backend (default: local
  `sqlite:///mlflow.db`). Code: `src/fraud_detector/mlops/registry.py`.
* **Promotion gate.** Champion and challenger are scored on the *same* held-out rows
  (`retrain.holdout_size`, never used for training); the challenger is promoted only if
  `retrain.metric` (default average precision) improves by more than
  `retrain.min_improvement`. Equal is not better. Code + tests:
  `mlops/promotion.py`, `tests/test_promotion.py`, `tests/test_retrain.py`.
* **Drift reference.** At training time `build_reference` stores quantile bins, bin
  proportions, a bounded sample (KS) and category frequencies of the model's inputs;
  it is logged as an artifact of the model version, so drift is always measured
  against the data the *served* model saw. Thresholds (`drift.*` in the config):
  PSI >= 0.2, or KS p < 0.01 with D >= 0.1; the report is drifted when at least
  `min_drifted_features` features breach. Code: `monitoring/drift.py`.
* **Retraining.** `fraud-pipeline retrain --trigger drift|schedule|manual` runs drift
  gate -> holdout split -> train challenger -> compare -> promote, and prints a JSON
  `RetrainResult`. Code: `mlops/retrain.py`.

```bash
fraud-pipeline drift-check --current data/current.parquet                 # JSON report
fraud-pipeline drift-check --current data/current.parquet --format prometheus --fail-on-drift
fraud-pipeline retrain --trigger drift --data data/train.parquet --current data/current.parquet
```

`--fail-on-drift` exits with code 3 when drift is detected. The Prometheus output
(`fraud_detector_drift_psi{feature=...}`, `..._ks_statistic`, `..._feature_drifted`,
`..._detected`) is meant for a Pushgateway or the node-exporter textfile collector.

## Deploy

### Container

```bash
docker build -t trade-fraud-intelligence:dev .
docker run --rm -p 8080:8080 \
  -e MLFLOW_TRACKING_URI=http://mlflow:5000 \
  -e FRAUD_MODEL_URI=models:/customs-fraud-detector@champion \
  trade-fraud-intelligence:dev
```

Multi-stage build, runs as non-root on port 8080, and works under an arbitrary UID in
group 0 with a read-only root filesystem (`HOME=/tmp`, app files group-0 owned with
`g=u`), which is what OpenShift's restricted SCC requires. The same image runs the
CLI (`fraud-pipeline ...`) for the CronJobs.

| Variable | Purpose | Default |
|---|---|---|
| `MLFLOW_TRACKING_URI` | MLflow tracking server (also registry unless `MLFLOW_REGISTRY_URI` is set) | `sqlite:///mlflow.db` (config) |
| `FRAUD_MODEL_URI` | Model to serve: `models:/...`, `runs:/...` or a local directory | `models:/customs-fraud-detector@champion` |
| `FRAUD_MODEL_RELOAD_SECONDS` | Poll interval for hot-swapping when the alias moves (0 = off) | `0` |
| `FRAUD_DETECTOR_CONFIG` | YAML config (thresholds, hyperparameters) | `config/model_config.yaml` |

### Kubernetes (kustomize)

```bash
kubectl apply -k deploy/k8s/base -n fraud-detection
```

`deploy/k8s/base` contains:

* `Deployment` (2 replicas): startup/liveness probe on `/health`, readiness on `/ready`
  (503 until a model is loaded), CPU/memory requests and limits, `runAsNonRoot`,
  seccomp `RuntimeDefault`, no fixed `runAsUser`, `readOnlyRootFilesystem` with an
  `emptyDir` on `/tmp`, all capabilities dropped; `PodDisruptionBudget`; `Service`.
* `ConfigMap` with `MLFLOW_TRACKING_URI`, `FRAUD_MODEL_URI`, reload interval.
* `CronJob` **drift-retrain** (daily 02:00 UTC): `fraud-pipeline retrain --trigger drift`.
* `CronJob` **scheduled-retrain** (weekly, Sunday 03:00 UTC): `--trigger schedule`.
* `PersistentVolumeClaim` for the labeled data and the recent request window
  (filled by an upstream export job, not part of this repo).

An MLflow tracking server is **not** deployed by these manifests; point
`MLFLOW_TRACKING_URI` at yours. The sqlite default is for local development only.

### OpenShift

```bash
oc apply -k deploy/k8s/overlays/openshift -n fraud-detection
```

The overlay reuses base unchanged (it is already restricted-SCC compatible), adds an
edge-TLS `Route`, and points the image at the internal registry.

Manifest checks: `tests/test_k8s_manifests.py` renders both kustomizations, checks the
security and wiring invariants, parses the CronJob args with the real CLI parser and
validates every core resource against the Kubernetes OpenAPI schema
(`kubernetes-validate --strict`). CI additionally renders with `kubectl kustomize`,
builds the image and smoke-tests it under an arbitrary UID.

## Reproducing the numbers

All commands run from the repository root after `pip install -r requirements.txt && pip install -e .`.

| Number | Command | Output |
|---|---|---|
| Model metrics (held-out, synthetic) | `python benchmarks/evaluate_synthetic.py --output benchmarks/results/evaluation.json` | [`evaluation.json`](benchmarks/results/evaluation.json) |
| Serving latency p50/p95/p99 | `python benchmarks/bench_serving.py --output benchmarks/results/serving.json` | [`serving.json`](benchmarks/results/serving.json) |
| Example `/predict` response | `make train`, then `FRAUD_MODEL_URI=artifacts/model_latest make serve` and the `curl` above | -- |

Data come from `fraud_detector.data.synthetic.generate_declarations` (fixed seeds), so
the model metrics are deterministic for a given set of library versions; latency
depends on the machine. `make evaluate` and `make bench` are shortcuts.


## Project Structure

```
trade-fraud-intelligence/
├── benchmarks/                 # evaluate_synthetic.py, bench_serving.py, results/*.json
├── config/
│   └── model_config.yaml       # hyperparameters, registry, drift + retrain thresholds
├── deploy/k8s/
│   ├── base/                   # Deployment, Service, ConfigMap, PVC, PDB, CronJobs
│   └── overlays/openshift/     # + Route
├── notebooks/
│   └── 01_exploration.ipynb
├── src/
│   └── fraud_detector/
│       ├── api/                # FastAPI app, schemas
│       ├── data/               # synthetic generator, parquet/csv IO
│       ├── explain/            # SHAP explainer
│       ├── features/           # engineering, selection
│       ├── mlops/              # registry (aliases), promotion gate, retrain pipeline
│       ├── models/             # ensemble, rule engine
│       ├── monitoring/         # PSI/KS drift
│       ├── training/           # trainer (MLflow logging + registration)
│       ├── cli.py              # fraud-pipeline CLI
│       ├── config.py
│       └── evaluation.py
├── tests/
├── Dockerfile
├── Makefile
├── pyproject.toml              # ruff, mypy, pytest, coverage config
├── requirements.txt
└── setup.py
```

## Development

```bash
pip install -e ".[dev]"

pytest tests/ --cov=fraud_detector   # coverage gate: 80% (pyproject.toml)
ruff check src tests benchmarks
mypy                                 # --strict on the whole package
```

CI (`.github/workflows/ci.yml`) runs tests with coverage on Python 3.9/3.10/3.11, ruff,
mypy, manifest rendering + schema validation, and a Docker build with a non-root smoke test.

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
