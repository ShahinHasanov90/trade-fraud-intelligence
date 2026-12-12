"""Drift monitoring tests on deterministic data: no-drift vs drift."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fraud_detector.config import DriftConfig
from fraud_detector.data.synthetic import generate_declarations
from fraud_detector.features.engineering import FeatureEngineer
from fraud_detector.monitoring.drift import (
    ReferenceSnapshot,
    build_reference,
    compute_drift,
    population_stability_index,
)

NUMERIC = ["x", "y"]
CATEGORICAL = ["cat"]


def _frame(seed: int, n: int = 4000, x_shift: float = 0.0, cat_p: tuple[float, float, float] = (0.6, 0.3, 0.1)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "x": rng.normal(x_shift, 1.0, n),
            "y": rng.exponential(2.0, n),
            "cat": rng.choice(["a", "b", "c"], size=n, p=list(cat_p)),
        }
    )


@pytest.fixture
def reference() -> ReferenceSnapshot:
    return build_reference(_frame(seed=1), NUMERIC, CATEGORICAL, n_bins=10, sample_size=2000)


class TestPSI:
    def test_identical_is_zero(self) -> None:
        assert population_stability_index([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0.0)

    def test_known_value(self) -> None:
        # (0.5-0.25)*ln(0.5/0.25) + (0.5-0.75)*ln(0.5/0.75)
        expected = 0.25 * np.log(2) + (-0.25) * np.log(0.5 / 0.75)
        assert population_stability_index([0.25, 0.75], [0.5, 0.5]) == pytest.approx(expected)

    def test_counts_are_normalised_and_empty_bins_finite(self) -> None:
        psi = population_stability_index([10, 10, 0], [0, 10, 10])
        assert np.isfinite(psi) and psi > 1.0

    def test_shape_mismatch(self) -> None:
        with pytest.raises(ValueError):
            population_stability_index([0.5, 0.5], [1.0])


class TestReference:
    def test_quantile_bins_are_balanced(self, reference: ReferenceSnapshot) -> None:
        props = reference.numeric["x"].proportions
        assert len(props) == 10
        assert max(props) - min(props) < 0.01
        assert len(reference.numeric["x"].sample) == 2000

    def test_categorical_frequencies(self, reference: ReferenceSnapshot) -> None:
        props = reference.categorical["cat"].proportions
        assert set(props) == {"a", "b", "c"}
        assert sum(props.values()) == pytest.approx(1.0)

    def test_roundtrip(self, reference: ReferenceSnapshot, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = reference.save(tmp_path / "ref" / "reference.json")
        loaded = ReferenceSnapshot.load(path)
        assert loaded == reference
        json.loads(path.read_text())  # valid JSON

    def test_missing_columns_are_skipped(self) -> None:
        ref = build_reference(_frame(1), ["x", "nope"], ["cat", "nope2"])
        assert set(ref.numeric) == {"x"} and set(ref.categorical) == {"cat"}

    def test_n_bins_validated(self) -> None:
        with pytest.raises(ValueError):
            build_reference(_frame(1), NUMERIC, n_bins=1)


class TestComputeDrift:
    def test_same_distribution_no_drift(self, reference: ReferenceSnapshot) -> None:
        report = compute_drift(reference, _frame(seed=2), DriftConfig(min_drifted_features=1))
        assert not report.is_drifted
        assert report.drifted_features == []
        assert all(f.psi < 0.05 for f in report.features)
        x = next(f for f in report.features if f.feature == "x")
        assert x.ks_statistic is not None and x.ks_statistic < 0.05

    def test_mean_shift_drifts_numeric_only(self, reference: ReferenceSnapshot) -> None:
        report = compute_drift(reference, _frame(seed=2, x_shift=1.0), DriftConfig())
        assert report.is_drifted
        assert report.drifted_features == ["x"]
        x = next(f for f in report.features if f.feature == "x")
        assert x.psi >= 0.2
        assert x.ks_pvalue is not None and x.ks_pvalue < 1e-10
        assert len(x.reasons) == 2  # PSI and KS both breached

    def test_categorical_mix_shift(self, reference: ReferenceSnapshot) -> None:
        report = compute_drift(reference, _frame(seed=2, cat_p=(0.1, 0.3, 0.6)), DriftConfig())
        assert report.drifted_features == ["cat"]
        cat = next(f for f in report.features if f.feature == "cat")
        assert cat.kind == "categorical" and cat.ks_statistic is None

    def test_unseen_category_goes_to_bucket(self, reference: ReferenceSnapshot) -> None:
        current = _frame(seed=2)
        current.loc[: len(current) // 2, "cat"] = "zzz"
        cat = next(f for f in compute_drift(reference, current).features if f.feature == "cat")
        assert cat.drifted
        assert cat.notes and "unseen" in cat.notes[0]

    def test_ks_effect_size_guard(self, reference: ReferenceSnapshot) -> None:
        # A tiny shift: KS may be "significant" at large n, but D stays below the guard.
        cfg = DriftConfig(psi_threshold=10.0, ks_pvalue_threshold=0.5, ks_statistic_threshold=0.2)
        report = compute_drift(reference, _frame(seed=2, n=20_000, x_shift=0.1), cfg)
        assert not report.is_drifted

    def test_min_drifted_features_threshold(self, reference: ReferenceSnapshot) -> None:
        report = compute_drift(reference, _frame(seed=2, x_shift=1.0), DriftConfig(min_drifted_features=2))
        assert report.drifted_features == ["x"]
        assert not report.is_drifted

    def test_missing_feature_reported(self, reference: ReferenceSnapshot) -> None:
        report = compute_drift(reference, _frame(seed=2).drop(columns=["y"]))
        assert report.missing_features == ["y"]

    def test_report_serialisation(self, reference: ReferenceSnapshot) -> None:
        report = compute_drift(reference, _frame(seed=2, x_shift=1.0))
        payload = json.loads(report.to_json())
        assert payload["is_drifted"] is True
        assert payload["drifted_features"] == ["x"]
        assert payload["thresholds"]["psi_threshold"] == 0.2

        prom = report.to_prometheus()
        assert '# TYPE fraud_detector_drift_psi gauge' in prom
        assert 'fraud_detector_drift_feature_drifted{feature="x"} 1.0' in prom
        assert "fraud_detector_drift_detected 1.0" in prom
        assert 'fraud_detector_drift_ks_statistic{feature="cat"}' not in prom
        for line in prom.splitlines():
            if not line.startswith("#"):
                float(line.rsplit(" ", 1)[1])  # every sample value parses


def test_end_to_end_on_engineered_synthetic_declarations() -> None:
    """Training vs a fresh sample of the same generator: stable. Values x1.8: drift."""
    eng = FeatureEngineer()
    train = eng.transform(generate_declarations(8000, seed=1))
    numeric = ["price_per_kg", "declared_value_log", "weight_log", "quantity_log"]
    ref = build_reference(train, numeric, ["origin_country", "transport_mode"])

    same = compute_drift(ref, eng.transform(generate_declarations(4000, seed=2)))
    assert not same.is_drifted

    inflated = compute_drift(ref, eng.transform(generate_declarations(4000, seed=2, value_scale=1.8)))
    assert inflated.is_drifted
    assert "price_per_kg" in inflated.drifted_features
    assert "weight_log" not in inflated.drifted_features
