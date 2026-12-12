"""End-to-end retraining: bootstrap, drift gate, reject-equal, promote-better."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from fraud_detector.config import AppConfig
from fraud_detector.data.synthetic import generate_declarations
from fraud_detector.mlops.registry import get_alias_version
from fraud_detector.mlops.retrain import run_retrain


def _alias(cfg: AppConfig, alias: str) -> str | None:
    mv = get_alias_version(MlflowClient(), cfg.registry.model_name, alias)
    return None if mv is None else str(mv.version)


def test_drift_gate_and_equal_challenger(tiny_config: AppConfig, labeled_df: pd.DataFrame) -> None:
    # No champion yet: the drift trigger bootstraps one.
    first = run_retrain(tiny_config, labeled_df, trigger="drift")
    assert first.status == "promoted"
    assert first.champion_version_before is None
    assert first.champion_version_after == first.challenger_version == "1"
    assert _alias(tiny_config, "champion") == "1"
    assert first.n_holdout == int(len(labeled_df) * tiny_config.retrain.holdout_size)

    # Same distribution: drift gate stops the run, nothing is trained.
    stable = run_retrain(tiny_config, labeled_df, trigger="drift", current=generate_declarations(3000, seed=99))
    assert stable.status == "skipped_no_drift"
    assert stable.drift is not None and stable.drift["is_drifted"] is False
    assert stable.challenger_version is None
    assert _alias(tiny_config, "champion") == "1"

    # Drifted window: a challenger is trained. Same labeled data + same seeds
    # gives an identical model, and "equal" must not be promoted.
    drifted = run_retrain(
        tiny_config, labeled_df, trigger="drift", current=generate_declarations(3000, seed=99, value_scale=1.8)
    )
    assert drifted.drift is not None and drifted.drift["is_drifted"] is True
    assert drifted.challenger_version == "2"
    assert drifted.status == "rejected"
    assert drifted.decision is not None and drifted.decision["promote"] is False
    assert drifted.holdout_metrics["champion"] == pytest.approx(drifted.holdout_metrics["challenger"])
    assert _alias(tiny_config, "champion") == "1"
    assert _alias(tiny_config, "challenger") == "2"


def test_better_challenger_is_promoted(tiny_config: AppConfig, labeled_df: pd.DataFrame) -> None:
    # Champion trained on shuffled labels (no signal) ...
    noisy = labeled_df.copy()
    noisy["is_fraud"] = np.random.default_rng(0).permutation(noisy["is_fraud"].to_numpy())
    weak = run_retrain(tiny_config, noisy, trigger="manual")
    assert weak.status == "promoted"

    # ... is replaced by a challenger trained on the real labels.
    strong = run_retrain(tiny_config, labeled_df, trigger="schedule")
    assert strong.status == "promoted"
    assert strong.decision is not None
    assert strong.decision["challenger_score"] > strong.decision["champion_score"]
    assert _alias(tiny_config, "champion") == "2"
    assert _alias(tiny_config, "previous") == "1"

    tags = MlflowClient().get_model_version(tiny_config.registry.model_name, "2").tags
    assert "holdout_avg_precision" in tags and "promotion_reason" in tags


def test_validation(tiny_config: AppConfig, labeled_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        run_retrain(tiny_config, labeled_df, trigger="nightly")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_retrain(tiny_config, labeled_df.drop(columns=["is_fraud"]))
    run_retrain(tiny_config, labeled_df, trigger="manual")
    with pytest.raises(ValueError, match="current data"):
        run_retrain(tiny_config, labeled_df, trigger="drift", current=None)
