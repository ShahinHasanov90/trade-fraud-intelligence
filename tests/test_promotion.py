"""Champion/challenger promotion: pure decision logic + registry aliases."""

from __future__ import annotations

import math

import pytest
from mlflow import MlflowClient

from fraud_detector.config import AppConfig
from fraud_detector.mlops.promotion import decide_promotion, promote
from fraud_detector.mlops.registry import (
    build_model_uri,
    configure_mlflow,
    get_alias_version,
    load_registered_model,
)
from fraud_detector.training.trainer import FraudModelTrainer


class TestDecidePromotion:
    def test_no_champion_promotes(self) -> None:
        d = decide_promotion(0.40, None)
        assert d.promote and "no usable champion" in d.reason

    def test_better_challenger_promotes(self) -> None:
        d = decide_promotion(0.42, 0.40)
        assert d.promote
        assert d.challenger_score == 0.42 and d.champion_score == 0.40

    def test_equal_is_not_better(self) -> None:
        assert not decide_promotion(0.40, 0.40).promote

    def test_worse_challenger_rejected(self) -> None:
        assert not decide_promotion(0.35, 0.40).promote

    def test_min_improvement_margin(self) -> None:
        assert not decide_promotion(0.405, 0.40, min_improvement=0.01).promote
        assert decide_promotion(0.415, 0.40, min_improvement=0.01).promote

    def test_nan_challenger_never_promotes(self) -> None:
        assert not decide_promotion(math.nan, 0.40).promote
        assert not decide_promotion(math.nan, None).promote

    def test_nan_champion_treated_as_missing(self) -> None:
        assert decide_promotion(0.1, math.nan).promote

    @pytest.mark.parametrize("kwargs", [{"metric": "accuracy"}, {"min_improvement": -0.1}])
    def test_validation(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            decide_promotion(0.5, 0.4, **kwargs)  # type: ignore[arg-type]

    def test_to_dict(self) -> None:
        assert decide_promotion(0.5, 0.4, metric="roc_auc").to_dict()["metric"] == "roc_auc"


def test_train_registers_challenger_and_promote_moves_aliases(tiny_config: AppConfig, labeled_df) -> None:  # type: ignore[no-untyped-def]
    reg = tiny_config.registry

    def version(alias: str, name: str = reg.model_name) -> str | None:
        mv = get_alias_version(MlflowClient(), name, alias)
        return None if mv is None else str(mv.version)

    t1 = FraudModelTrainer(config=tiny_config)
    t1.train(df=labeled_df)
    assert t1.registered_version == "1"

    client = MlflowClient()
    assert version(reg.challenger_alias) == "1"
    assert version(reg.champion_alias) is None
    assert version(reg.champion_alias, name="does-not-exist") is None

    assert promote(client, reg, "1") is None
    assert version(reg.champion_alias) == "1"

    t2 = FraudModelTrainer(config=tiny_config)
    t2.train(df=labeled_df)
    assert t2.registered_version == "2"
    assert version(reg.challenger_alias) == "2"

    assert promote(client, reg, "2") == "1"
    assert version(reg.champion_alias) == "2"
    assert version(reg.previous_alias) == "1"

    # Serving path: models:/<name>@champion resolves to v2 with its drift reference.
    loaded = load_registered_model(build_model_uri(reg.model_name, reg.champion_alias))
    assert loaded.model.feature_names == t2.model.feature_names  # type: ignore[union-attr]
    assert loaded.reference is not None
    assert set(loaded.reference.numeric) == set(loaded.model.feature_names)
    assert set(loaded.reference.categorical) == set(tiny_config.drift.categorical_features)


def test_tracking_uri_env_overrides_config(tiny_config: AppConfig, tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    env_uri = f"sqlite:///{tmp_path / 'env.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", env_uri)
    tracking, registry = configure_mlflow(tiny_config.mlflow, set_experiment=False)
    assert tracking == env_uri
    assert registry == env_uri  # a remote tracking server hosts the registry too

    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "sqlite:///other.db")
    assert configure_mlflow(tiny_config.mlflow, set_experiment=False)[1] == "sqlite:///other.db"


def test_config_uris_without_env(tiny_config: AppConfig) -> None:
    tracking, registry = configure_mlflow(tiny_config.mlflow, set_experiment=False)
    assert tracking == tiny_config.mlflow.tracking_uri
    assert registry == tiny_config.mlflow.registry_uri
