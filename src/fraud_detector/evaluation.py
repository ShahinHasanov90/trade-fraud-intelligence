"""Model evaluation helpers shared by training, retraining and benchmarks."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraud_detector.features.engineering import FeatureEngineer
from fraud_detector.models.ensemble import FraudEnsemble

__all__ = [
    "SUPPORTED_METRICS",
    "build_feature_matrix",
    "classification_metrics",
    "evaluate_model",
]

SUPPORTED_METRICS: tuple[str, ...] = ("precision", "recall", "f1", "roc_auc", "avg_precision")


def classification_metrics(
    y_true: npt.ArrayLike,
    y_scores: npt.ArrayLike,
    threshold: float,
) -> dict[str, float]:
    """Precision/recall/F1 at ``threshold`` plus ranking metrics (ROC-AUC, AP).

    Ranking metrics are NaN when ``y_true`` contains a single class.
    """
    y = np.asarray(y_true).astype(int)
    scores = np.asarray(y_scores, dtype=np.float64)
    preds = (scores >= threshold).astype(int)
    single_class = len(np.unique(y)) < 2
    return {
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "roc_auc": math.nan if single_class else float(roc_auc_score(y, scores)),
        "avg_precision": math.nan if single_class else float(average_precision_score(y, scores)),
    }


def build_feature_matrix(
    model: FraudEnsemble,
    df: pd.DataFrame,
    engineer: FeatureEngineer | None = None,
    engineered: bool = False,
) -> pd.DataFrame:
    """Build the model's input matrix from raw (or already engineered) declarations.

    Columns are taken from ``model.feature_names`` -- the exact features the
    model was trained on after feature selection -- so training and serving
    cannot silently disagree on the schema.
    """
    if not model.feature_names:
        raise ValueError("Model has no recorded feature_names; train it on a DataFrame.")
    frame = df if engineered else (engineer or FeatureEngineer()).transform(df)
    missing = [c for c in model.feature_names if c not in frame.columns]
    if missing:
        raise KeyError(f"Input is missing model features: {missing}")
    return frame[model.feature_names].astype(np.float64)


def evaluate_model(
    model: FraudEnsemble,
    df: pd.DataFrame,
    target_column: str = "is_fraud",
    engineer: FeatureEngineer | None = None,
) -> dict[str, float]:
    """Score raw labeled declarations and return metrics at the model's threshold."""
    X = build_feature_matrix(model, df, engineer=engineer)
    scores = model.predict_proba(X)
    return classification_metrics(
        df[target_column].to_numpy(), scores, model.ensemble_config.fraud_threshold
    )
