"""Shared fixtures: small, fast model configs and an isolated MLflow store."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fraud_detector.config import (
    AppConfig,
    IsolationForestConfig,
    MLflowConfig,
    TrainingConfig,
    XGBoostConfig,
)
from fraud_detector.data.synthetic import generate_declarations


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let a developer's MLflow / model env vars leak into tests."""
    for var in ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI", "FRAUD_MODEL_URI", "FRAUD_DETECTOR_CONFIG"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def tiny_config(tmp_path: Path) -> AppConfig:
    """Fast-training config backed by a throwaway sqlite MLflow store."""
    db_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    cfg = AppConfig(
        isolation_forest=IsolationForestConfig(n_estimators=30, contamination=0.02, random_state=0),
        xgboost=XGBoostConfig(
            n_estimators=40, max_depth=3, learning_rate=0.2, scale_pos_weight=20, random_state=0
        ),
        training=TrainingConfig(cv_folds=0, random_state=0),
        mlflow=MLflowConfig(
            experiment_name="test",
            tracking_uri=db_uri,
            registry_uri=db_uri,
            artifact_location=str(tmp_path / "mlruns"),
        ),
    )
    cfg.api.model_path = str(tmp_path / "no-local-model")
    return cfg


@pytest.fixture(scope="session")
def labeled_df() -> pd.DataFrame:
    return generate_declarations(6000, seed=11)
