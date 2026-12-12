"""Deterministic synthetic customs declarations.

The repository ships no real declarations, so every number it reports
(model metrics, latency, drift examples) is produced from this generator.
The data is *synthetic*: it has a planted, partially overlapping fraud
signal (undervaluation and a riskier origin mix) and says nothing about
performance on real customs data.

The same ``seed`` always yields the same frame, which is what makes the
benchmarks and tests reproducible.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

__all__ = ["CommodityProfile", "COMMODITY_CATALOG", "generate_declarations"]


@dataclass(frozen=True)
class CommodityProfile:
    """Typical unit economics for one HS code."""

    hs_code: str
    price_per_kg_usd: float
    unit_weight_kg: float


# Rough, illustrative unit economics -- not sourced from any tariff database.
COMMODITY_CATALOG: tuple[CommodityProfile, ...] = (
    CommodityProfile("8471.30", 400.0, 2.0),  # portable computers
    CommodityProfile("8517.13", 800.0, 0.2),  # smartphones
    CommodityProfile("6109.10", 20.0, 0.2),  # cotton T-shirts
    CommodityProfile("6403.99", 35.0, 0.9),  # footwear
    CommodityProfile("2402.20", 60.0, 0.02),  # cigarettes
    CommodityProfile("2208.30", 15.0, 1.2),  # whisky
    CommodityProfile("0901.21", 9.0, 0.5),  # roasted coffee
    CommodityProfile("3004.90", 120.0, 0.1),  # medicaments
    CommodityProfile("9403.60", 6.0, 25.0),  # wooden furniture
    CommodityProfile("8708.99", 12.0, 3.0),  # vehicle parts
)

_ORIGINS: tuple[str, ...] = (
    "CN", "DE", "VN", "TR", "US", "IN", "AE", "NG", "HK", "MY", "PK", "TH", "GB", "IT",
)
# Legitimate origin mix and the (riskier) mix used for fraudulent rows.
_LEGIT_ORIGIN_P: tuple[float, ...] = (
    0.22, 0.12, 0.08, 0.09, 0.08, 0.08, 0.05, 0.02, 0.05, 0.04, 0.03, 0.04, 0.05, 0.05,
)
_FRAUD_ORIGIN_P: tuple[float, ...] = (
    0.30, 0.03, 0.10, 0.08, 0.02, 0.09, 0.10, 0.08, 0.08, 0.03, 0.06, 0.01, 0.01, 0.01,
)
_DESTINATIONS: tuple[str, ...] = ("US", "DE", "GB", "NL", "FR")
_TRANSPORT_MODES: tuple[str, ...] = ("sea", "air", "road", "rail")
_TRANSPORT_P: tuple[float, ...] = (0.55, 0.25, 0.15, 0.05)


def _normalised(p: Mapping[str, float], keys: tuple[str, ...]) -> npt.NDArray[np.float64]:
    weights = np.array([max(float(p.get(k, 0.0)), 0.0) for k in keys])
    total = weights.sum()
    if total <= 0:
        raise ValueError("origin_probs must put positive mass on at least one known origin")
    return np.asarray(weights / total, dtype=np.float64)


def generate_declarations(
    n_rows: int,
    seed: int = 42,
    fraud_rate: float = 0.03,
    value_scale: float = 1.0,
    weight_scale: float = 1.0,
    origin_probs: Mapping[str, float] | None = None,
    label_noise: float = 0.005,
) -> pd.DataFrame:
    """Generate labeled synthetic declarations.

    Args:
        n_rows: Number of declarations.
        seed: Seed for ``numpy.random.default_rng``; same seed, same frame.
        fraud_rate: Share of rows generated with the fraud pattern.
        value_scale: Multiplier on declared values (e.g. 1.6 simulates
            inflation / a currency move -- a drift scenario).
        weight_scale: Multiplier on unit weights (another drift knob).
        origin_probs: Optional override of the legitimate origin mix,
            keyed by ISO-2 code (drift scenario: a new sourcing pattern).
        label_noise: Share of labels flipped at random, so the task is not
            perfectly separable.

    Returns:
        DataFrame with the request fields of ``DeclarationRequest`` plus an
        ``is_fraud`` label (0/1).
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    if not 0.0 <= fraud_rate < 1.0:
        raise ValueError("fraud_rate must be in [0, 1)")

    rng = np.random.default_rng(seed)

    is_fraud = rng.random(n_rows) < fraud_rate

    commodity_idx = rng.integers(0, len(COMMODITY_CATALOG), size=n_rows)
    base_price = np.array([COMMODITY_CATALOG[i].price_per_kg_usd for i in commodity_idx])
    base_unit_w = np.array([COMMODITY_CATALOG[i].unit_weight_kg for i in commodity_idx])
    hs_codes = np.array([COMMODITY_CATALOG[i].hs_code for i in commodity_idx])

    quantity = np.maximum(1, np.round(rng.lognormal(mean=3.5, sigma=1.0, size=n_rows))).astype(int)
    unit_weight = base_unit_w * rng.lognormal(0.0, 0.25, size=n_rows) * weight_scale
    weight_kg = np.round(quantity * unit_weight, 3)
    weight_kg = np.maximum(weight_kg, 0.001)

    # Natural price dispersion overlaps with the fraud pattern on purpose.
    price_per_kg = base_price * rng.lognormal(0.0, 0.35, size=n_rows)
    undervaluation = rng.uniform(0.2, 0.6, size=n_rows)
    price_per_kg = np.where(is_fraud, price_per_kg * undervaluation, price_per_kg)
    # Fraudsters also over-declare weight a bit to make the unit price look plausible.
    weight_kg = np.where(is_fraud, weight_kg * rng.uniform(1.0, 1.6, size=n_rows), weight_kg)
    declared_value = np.round(np.maximum(price_per_kg * weight_kg * value_scale, 1.0), 2)

    legit_p = (
        _normalised(origin_probs, _ORIGINS) if origin_probs is not None else np.array(_LEGIT_ORIGIN_P)
    )
    legit_p = legit_p / legit_p.sum()
    fraud_p = np.array(_FRAUD_ORIGIN_P) / np.sum(_FRAUD_ORIGIN_P)
    origin_legit = rng.choice(_ORIGINS, size=n_rows, p=legit_p)
    origin_fraud = rng.choice(_ORIGINS, size=n_rows, p=fraud_p)
    origin = np.where(is_fraud, origin_fraud, origin_legit)

    destination = rng.choice(_DESTINATIONS, size=n_rows)
    transport = rng.choice(_TRANSPORT_MODES, size=n_rows, p=_TRANSPORT_P)
    importer = rng.integers(1, 2000, size=n_rows)

    labels = is_fraud.astype(int)
    flip = rng.random(n_rows) < label_noise
    labels = np.where(flip, 1 - labels, labels)

    return pd.DataFrame(
        {
            "declaration_id": [f"SYN-{seed}-{i:07d}" for i in range(n_rows)],
            "hs_code": hs_codes,
            "declared_value_usd": declared_value,
            "weight_kg": weight_kg,
            "quantity": quantity,
            "origin_country": origin,
            "destination_country": destination,
            "importer_id": [f"IMP-{i:04d}" for i in importer],
            "transport_mode": transport,
            "is_fraud": labels.astype(int),
        }
    )
