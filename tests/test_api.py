"""FastAPI serving tests: model resolution (registry / path / fallback) and scoring."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from fraud_detector.api import app as app_module
from fraud_detector.config import AppConfig
from fraud_detector.mlops.promotion import promote
from fraud_detector.mlops.registry import parse_alias_uri
from fraud_detector.training.trainer import FraudModelTrainer

PAYLOAD = {
    "declaration_id": "DCL-TEST-1",
    "hs_code": "8471.30",
    "declared_value_usd": 1200.0,
    "weight_kg": 15.5,
    "quantity": 50,
    "origin_country": "CN",
    "destination_country": "US",
    "importer_id": "IMP-0001",
    "transport_mode": "sea",
}


def _write_config(cfg: AppConfig, path: Path) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "mlflow": {
                    "experiment_name": cfg.mlflow.experiment_name,
                    "tracking_uri": cfg.mlflow.tracking_uri,
                    "registry_uri": cfg.mlflow.registry_uri,
                    "artifact_location": cfg.mlflow.artifact_location,
                },
                "api": {"model_path": cfg.api.model_path},
            }
        )
    )
    return path


@pytest.fixture
def exported_model(tiny_config: AppConfig, labeled_df: pd.DataFrame, tmp_path: Path) -> Path:
    out = tmp_path / "exported"
    FraudModelTrainer(config=tiny_config).train(df=labeled_df, register=False, export_dir=out)
    return out


def _client(monkeypatch: pytest.MonkeyPatch, config_path: Path, model_uri: str | None = None) -> Iterator[TestClient]:
    monkeypatch.setenv("FRAUD_DETECTOR_CONFIG", str(config_path))
    if model_uri is not None:
        monkeypatch.setenv("FRAUD_MODEL_URI", model_uri)
    with TestClient(app_module.app) as client:
        yield client


def test_serves_local_model_path(tiny_config: AppConfig, exported_model: Path, tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cfg_path = _write_config(tiny_config, tmp_path / "cfg.yaml")
    for client in _client(monkeypatch, cfg_path, str(exported_model)):
        health = client.get("/health").json()
        assert health["model_loaded"] is True and health["model_source"] == str(exported_model)
        assert client.get("/ready").status_code == 200

        body = client.post("/predict", json=PAYLOAD).json()
        assert body["declaration_id"] == "DCL-TEST-1"
        assert 0.0 <= body["fraud_score"] <= 1.0
        assert body["risk_level"] in {"low", "medium", "high", "critical"}

        batch = client.post("/predict/batch", json={"declarations": [PAYLOAD, {**PAYLOAD, "declaration_id": "B"}]})
        assert batch.status_code == 200 and batch.json()["total"] == 2


def test_serves_registry_champion(tiny_config: AppConfig, labeled_df: pd.DataFrame, tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    trainer = FraudModelTrainer(config=tiny_config)
    trainer.train(df=labeled_df)
    promote(MlflowClient(), tiny_config.registry, str(trainer.registered_version))

    cfg_path = _write_config(tiny_config, tmp_path / "cfg.yaml")
    for client in _client(monkeypatch, cfg_path):
        health = client.get("/health").json()
        assert health["model_source"] == "models:/customs-fraud-detector@champion"
        assert health["model_version"] == str(trainer.registered_version)
        assert client.post("/predict", json=PAYLOAD).status_code == 200


def test_hot_reload_when_champion_alias_moves(tiny_config: AppConfig, labeled_df: pd.DataFrame, tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    t1 = FraudModelTrainer(config=tiny_config)
    t1.train(df=labeled_df)
    client_reg = MlflowClient()  # after the trainer has pointed MLflow at the test store
    promote(client_reg, tiny_config.registry, str(t1.registered_version))

    monkeypatch.setenv("FRAUD_MODEL_RELOAD_SECONDS", "0.2")
    cfg_path = _write_config(tiny_config, tmp_path / "cfg.yaml")
    for client in _client(monkeypatch, cfg_path):
        assert client.get("/health").json()["model_version"] == "1"

        t2 = FraudModelTrainer(config=tiny_config)
        t2.train(df=labeled_df)
        promote(client_reg, tiny_config.registry, str(t2.registered_version))

        deadline = time.monotonic() + 30
        while client.get("/health").json()["model_version"] != "2" and time.monotonic() < deadline:
            time.sleep(0.2)
        assert client.get("/health").json()["model_version"] == "2"
        assert client.post("/predict", json=PAYLOAD).status_code == 200


def test_parse_alias_uri() -> None:
    assert parse_alias_uri("models:/a-b@champion") == ("a-b", "champion")
    assert parse_alias_uri("models:/a/3") is None
    assert parse_alias_uri("runs:/abc/model") is None


def test_falls_back_to_local_dir_when_registry_empty(tiny_config: AppConfig, exported_model: Path, tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    tiny_config.api.model_path = str(exported_model)
    cfg_path = _write_config(tiny_config, tmp_path / "cfg.yaml")
    # Registry reachable but without a champion -> local fallback.
    for client in _client(monkeypatch, cfg_path):
        assert client.get("/health").json()["model_source"] == str(exported_model)

    # No local sqlite store at all -> registry skipped, local fallback, and the
    # store is not created as a side effect.
    missing_db = tmp_path / "fresh" / "mlflow.db"
    tiny_config.mlflow.tracking_uri = tiny_config.mlflow.registry_uri = f"sqlite:///{missing_db}"
    cfg_path = _write_config(tiny_config, tmp_path / "cfg2.yaml")
    for client in _client(monkeypatch, cfg_path):
        assert client.get("/health").json()["model_source"] == str(exported_model)
    assert not missing_db.exists()


def test_no_model_not_ready(tiny_config: AppConfig, tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cfg_path = _write_config(tiny_config, tmp_path / "cfg.yaml")
    for client in _client(monkeypatch, cfg_path, str(tmp_path / "missing")):
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 503 and ready.json()["model_loaded"] is False
        # Rule engine still answers; ML score falls back to 0.0
        body = client.post("/predict", json={**PAYLOAD, "origin_country": "XX"}).json()
        assert body["fraud_score"] == 0.0


def test_request_validation(tiny_config: AppConfig, tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cfg_path = _write_config(tiny_config, tmp_path / "cfg.yaml")
    for client in _client(monkeypatch, cfg_path, str(tmp_path / "missing")):
        assert client.post("/predict", json={**PAYLOAD, "weight_kg": -1}).status_code == 422
