"""CLI tests: data generation, drift-check output formats and exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fraud_detector.cli import EXIT_DRIFT, main
from fraud_detector.data.io import load_frame
from fraud_detector.data.synthetic import generate_declarations
from fraud_detector.features.engineering import FeatureEngineer
from fraud_detector.monitoring.drift import build_reference


@pytest.fixture
def reference_path(tmp_path: Path) -> Path:
    train = FeatureEngineer().transform(generate_declarations(6000, seed=1))
    ref = build_reference(train, ["price_per_kg", "declared_value_log", "weight_log"], ["origin_country"])
    return ref.save(tmp_path / "reference.json")


def test_generate_data(tmp_path: Path) -> None:
    out = tmp_path / "d.parquet"
    assert main(["generate-data", "--rows", "300", "--seed", "4", "--out", str(out)]) == 0
    assert len(load_frame(out)) == 300


def _gen(tmp_path: Path, name: str, **kwargs: str) -> Path:
    out = tmp_path / name
    args = ["generate-data", "--rows", "3000", "--seed", "2", "--out", str(out)]
    for k, v in kwargs.items():
        args += [f"--{k.replace('_', '-')}", v]
    main(args)
    return out


def test_drift_check_json_no_drift(tmp_path: Path, reference_path: Path) -> None:
    current = _gen(tmp_path, "ok.parquet")
    out = tmp_path / "report.json"
    code = main(["drift-check", "--reference", str(reference_path), "--current", str(current),
                 "--output", str(out), "--fail-on-drift"])
    assert code == 0
    assert json.loads(out.read_text())["is_drifted"] is False


def test_drift_check_prometheus_with_drift(tmp_path: Path, reference_path: Path) -> None:
    current = _gen(tmp_path, "drift.csv", value_scale="1.8")
    out = tmp_path / "drift.prom"
    args = ["drift-check", "--reference", str(reference_path), "--current", str(current),
            "--format", "prometheus", "--output", str(out)]
    assert main(args) == 0  # reporting only
    assert main([*args, "--fail-on-drift"]) == EXIT_DRIFT
    assert "fraud_detector_drift_detected 1.0" in out.read_text()


def test_train_and_retrain_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "mlflow.db"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "isolation_forest: {n_estimators: 20}\n"
        "xgboost: {n_estimators: 20, max_depth: 3}\n"
        "training: {cv_folds: 0}\n"
        f"mlflow: {{tracking_uri: 'sqlite:///{db}', registry_uri: 'sqlite:///{db}', "
        f"artifact_location: '{tmp_path / 'mlruns'}'}}\n"
    )
    data = _gen(tmp_path, "train.parquet")
    summary = tmp_path / "train.json"
    assert main(["--config", str(cfg), "train", "--data", str(data), "--output", str(summary),
                 "--export-dir", str(tmp_path / "model")]) == 0
    payload = json.loads(summary.read_text())
    assert payload["registered_version"] == "1" and payload["alias"] == "challenger"
    assert (tmp_path / "model" / "reference.json").exists()

    result = tmp_path / "retrain.json"
    assert main(["--config", str(cfg), "retrain", "--trigger", "schedule", "--data", str(data),
                 "--output", str(result)]) == 0
    assert json.loads(result.read_text())["status"] == "promoted"

    # drift-check defaults to the champion's reference from the registry
    report = tmp_path / "r.json"
    assert main(["--config", str(cfg), "drift-check", "--current", str(data), "--output", str(report)]) == 0
    assert json.loads(report.read_text())["is_drifted"] is False
