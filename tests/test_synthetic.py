"""Tests for the deterministic synthetic data generator."""

from __future__ import annotations

import pandas as pd
import pytest

from fraud_detector.data.io import load_frame, save_frame
from fraud_detector.data.synthetic import generate_declarations


def test_same_seed_same_frame() -> None:
    pd.testing.assert_frame_equal(generate_declarations(500, seed=3), generate_declarations(500, seed=3))


def test_different_seed_differs() -> None:
    a = generate_declarations(500, seed=3)
    b = generate_declarations(500, seed=4)
    assert not a["declared_value_usd"].equals(b["declared_value_usd"])


def test_schema_and_fraud_rate() -> None:
    df = generate_declarations(20_000, seed=0, fraud_rate=0.03)
    assert {"declaration_id", "hs_code", "declared_value_usd", "weight_kg", "quantity",
            "origin_country", "destination_country", "importer_id", "transport_mode",
            "is_fraud"} <= set(df.columns)
    assert df["declaration_id"].is_unique
    assert (df["declared_value_usd"] > 0).all() and (df["weight_kg"] > 0).all()
    assert 0.02 < df["is_fraud"].mean() < 0.045


def test_value_scale_shifts_values() -> None:
    base = generate_declarations(2000, seed=5)
    shifted = generate_declarations(2000, seed=5, value_scale=2.0)
    ratio = shifted["declared_value_usd"].median() / base["declared_value_usd"].median()
    assert ratio == pytest.approx(2.0, rel=0.01)


@pytest.mark.parametrize("bad", [{"n_rows": 0}, {"n_rows": 10, "fraud_rate": 1.5}])
def test_invalid_args(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generate_declarations(**bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_io_roundtrip(tmp_path, suffix: str) -> None:  # type: ignore[no-untyped-def]
    df = generate_declarations(50, seed=1)
    path = save_frame(df, tmp_path / f"d{suffix}")
    back = load_frame(path)
    assert list(back.columns) == list(df.columns)
    assert back["hs_code"].tolist() == df["hs_code"].tolist()


def test_io_rejects_unknown_suffix(tmp_path) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        load_frame(tmp_path / "d.json")
