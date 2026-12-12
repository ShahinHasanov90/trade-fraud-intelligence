# Changelog

## [Unreleased]
### Added
- MLflow Model Registry integration with aliases (`@challenger` on every trained
  version, `@champion` served, `@previous` for rollback); tracking/registry URIs
  configurable via `MLFLOW_TRACKING_URI` / `MLFLOW_REGISTRY_URI`.
- Champion/challenger promotion gate on a shared held-out set (`mlops/promotion.py`).
- PSI/KS drift monitoring against a training-time reference snapshot, JSON and
  Prometheus output (`monitoring/drift.py`, `fraud-pipeline drift-check`).
- `fraud-pipeline retrain` (drift/schedule/manual trigger) and Kubernetes CronJobs.
- Serving resolves `models:/<name>@champion` with a local-dev fallback, `/ready`
  endpoint, optional hot reload when the alias moves.
- Dockerfile (multi-stage, non-root, OpenShift arbitrary-UID compatible) and
  kustomize manifests (base + OpenShift overlay with Route).
- Deterministic synthetic data generator; benchmark scripts for model metrics and
  serving latency with committed results.
- ruff, mypy `--strict` (whole package) and coverage in CI.

### Fixed
- Serving built its feature matrix from all numeric columns instead of the features
  the model was trained on; it now uses the model's recorded feature list.
- Pinned SQLAlchemy < 2.1: MLflow 2.x's SQL store does not import with 2.1.
- Set `OMP_WAIT_POLICY=PASSIVE` by default: scikit-learn and XGBoost each load their
  own libgomp, and active spinning made XGBoost fits ~80x slower on a 4-vCPU VM.

### Removed
- Unverified performance claims (precision/recall/AUC table on a non-public test set,
  "sub-100ms p95", "40+ features"). Numbers in the README are now produced by
  `benchmarks/` on synthetic data.

## [1.2.0] - 2026-02-10
### Added
- SHAP explainability layer for all predictions
- Batch scoring endpoint for historical audit workflows
- MLflow experiment tracking integration

### Changed
- Upgraded XGBoost ensemble with hyperparameter tuning
- Improved feature engineering (derived ratio, z-score and partner-risk features)

### Fixed
- Feature selection (variance and correlation filters). The precision figures
  previously listed here could not be reproduced and were removed.

## [1.0.0] - 2025-09-01
### Added
- Initial release: Rule engine + Isolation Forest ensemble
- FastAPI serving endpoint
- Feature engineering pipeline for customs declarations
