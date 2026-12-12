"""Trainer tests: CV path, file input, held-out evaluate(), drift reference."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from fraud_detector.config import AppConfig
from fraud_detector.data.io import save_frame
from fraud_detector.data.synthetic import generate_declarations
from fraud_detector.evaluation import build_feature_matrix, classification_metrics
from fraud_detector.models.ensemble import FraudEnsemble
from fraud_detector.training.trainer import FraudModelTrainer


def test_train_from_file_with_cv_and_evaluate(tiny_config: AppConfig, labeled_df: pd.DataFrame, tmp_path: Path) -> None:
    tiny_config.training.cv_folds = 2
    path = save_frame(labeled_df, tmp_path / "train.parquet")
    trainer = FraudModelTrainer(config=tiny_config)
    model = trainer.train(data_path=path, register=False)

    assert model.is_fitted and trainer.registered_version is None and trainer.model_uri is not None
    assert set(trainer.metrics) == {"precision", "recall", "f1", "roc_auc", "avg_precision"}
    assert trainer.reference is not None
    assert set(trainer.reference.numeric) == set(model.feature_names)

    holdout = trainer.evaluate(df=generate_declarations(2000, seed=123))
    assert 0.5 < holdout["roc_auc"] <= 1.0


def test_train_and_evaluate_validation(tiny_config: AppConfig) -> None:
    trainer = FraudModelTrainer(config=tiny_config)
    with pytest.raises(RuntimeError):
        trainer.evaluate(df=generate_declarations(10, seed=1))
    with pytest.raises(ValueError):
        trainer.train()


def test_classification_metrics_single_class_is_nan() -> None:
    m = classification_metrics([0, 0, 0], [0.1, 0.2, 0.9], threshold=0.5)
    assert m["precision"] == 0.0
    assert m["roc_auc"] != m["roc_auc"]  # NaN


def test_build_feature_matrix_validation() -> None:
    with pytest.raises(ValueError):
        build_feature_matrix(FraudEnsemble(), pd.DataFrame())
    model = FraudEnsemble()
    model.feature_names = ["not_a_feature"]
    with pytest.raises(KeyError):
        build_feature_matrix(model, generate_declarations(5, seed=1))
