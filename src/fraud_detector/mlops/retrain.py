"""Retraining pipeline: drift/schedule trigger -> challenger -> gated promotion.

Flow (one call of :func:`run_retrain`):

1. ``trigger="drift"``: compare the current window against the champion's
   training-time reference snapshot; stop early if nothing drifted.
   ``trigger="schedule"`` / ``"manual"`` skip the drift gate.
2. Split labeled data into a training part and a held-out part that no
   model has seen.
3. Train a challenger (registered as ``@challenger``).
4. Score challenger and current champion on the same held-out rows.
5. Promote (``@champion`` -> challenger, old champion -> ``@previous``) only
   if :func:`~fraud_detector.mlops.promotion.decide_promotion` says so.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import pandas as pd
from mlflow import MlflowClient
from sklearn.model_selection import train_test_split

from fraud_detector.config import AppConfig
from fraud_detector.evaluation import evaluate_model
from fraud_detector.features.engineering import FeatureEngineer
from fraud_detector.mlops.promotion import PromotionDecision, decide_promotion, promote
from fraud_detector.mlops.registry import (
    build_model_uri,
    configure_mlflow,
    get_alias_version,
    load_registered_model,
)
from fraud_detector.monitoring.drift import compute_drift
from fraud_detector.training.trainer import FraudModelTrainer

__all__ = ["RetrainResult", "Trigger", "run_retrain"]

logger = logging.getLogger(__name__)

Trigger = Literal["drift", "schedule", "manual"]
TARGET_COLUMN = "is_fraud"


@dataclass
class RetrainResult:
    """What a retraining run did, suitable for JSON logging."""

    trigger: str
    status: str  # skipped_no_drift | promoted | rejected
    champion_version_before: str | None = None
    champion_version_after: str | None = None
    challenger_version: str | None = None
    drift: dict[str, Any] | None = None
    decision: dict[str, Any] | None = None
    holdout_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    n_train: int = 0
    n_holdout: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_retrain(
    config: AppConfig,
    labeled: pd.DataFrame,
    trigger: Trigger = "manual",
    current: pd.DataFrame | None = None,
) -> RetrainResult:
    """Run one retraining cycle. See module docstring for the flow.

    Args:
        config: Application config (registry, drift, retrain sections).
        labeled: Labeled raw declarations used for training and holdout.
        trigger: ``"drift"`` gates on the drift check; others always train.
        current: Recent unlabeled raw declarations (required for ``"drift"``
            when a champion exists).
    """
    if trigger not in ("drift", "schedule", "manual"):
        raise ValueError(f"Unknown trigger {trigger!r}")
    if TARGET_COLUMN not in labeled.columns:
        raise ValueError(f"labeled data must contain {TARGET_COLUMN!r}")

    configure_mlflow(config.mlflow)
    client = MlflowClient()
    reg = config.registry
    engineer = FeatureEngineer()

    champion_mv = get_alias_version(client, reg.model_name, reg.champion_alias)
    champion = (
        load_registered_model(build_model_uri(reg.model_name, reg.champion_alias))
        if champion_mv is not None
        else None
    )
    result = RetrainResult(
        trigger=trigger,
        status="pending",
        champion_version_before=str(champion_mv.version) if champion_mv is not None else None,
    )

    # 1. Drift gate
    if trigger == "drift" and champion is not None:
        if current is None:
            raise ValueError("trigger='drift' needs current data when a champion exists")
        if champion.reference is None:
            raise ValueError("champion has no drift reference snapshot; cannot run drift gate")
        report = compute_drift(champion.reference, engineer.transform(current), config.drift)
        result.drift = report.to_dict()
        logger.info("Drift check: drifted=%s features=%s", report.is_drifted, report.drifted_features)
        if not report.is_drifted:
            result.status = "skipped_no_drift"
            result.champion_version_after = result.champion_version_before
            return result

    # 2. Holdout split -- never seen by the challenger's training
    rc = config.retrain
    train_df, holdout_df = train_test_split(
        labeled,
        test_size=rc.holdout_size,
        stratify=labeled[TARGET_COLUMN],
        random_state=rc.random_state,
    )
    result.n_train, result.n_holdout = len(train_df), len(holdout_df)

    # 3. Challenger
    trainer = FraudModelTrainer(config=config)
    challenger_model = trainer.train(df=train_df, register=True)
    if trainer.registered_version is None:
        raise RuntimeError("challenger was not registered (mlflow.log_models must be true)")
    result.challenger_version = trainer.registered_version

    # 4. Same held-out rows for both models
    challenger_metrics = evaluate_model(challenger_model, holdout_df, engineer=engineer)
    result.holdout_metrics["challenger"] = challenger_metrics
    champion_score: float | None = None
    if champion is not None:
        champion_metrics = evaluate_model(champion.model, holdout_df, engineer=engineer)
        result.holdout_metrics["champion"] = champion_metrics
        champion_score = champion_metrics[rc.metric]

    decision: PromotionDecision = decide_promotion(
        challenger_metrics[rc.metric], champion_score, rc.metric, rc.min_improvement
    )
    result.decision = decision.to_dict()
    client.set_model_version_tag(
        reg.model_name, trainer.registered_version, f"holdout_{rc.metric}", f"{challenger_metrics[rc.metric]:.6f}"
    )
    client.set_model_version_tag(reg.model_name, trainer.registered_version, "promotion_reason", decision.reason)

    # 5. Promote or keep the champion
    if decision.promote:
        promote(client, reg, trainer.registered_version)
        result.status = "promoted"
        result.champion_version_after = trainer.registered_version
    else:
        result.status = "rejected"
        result.champion_version_after = result.champion_version_before
    logger.info("Retrain %s: %s", result.status, decision.reason)
    return result
