"""Feature drift monitoring: PSI per feature, KS test for numeric features.

At training time :func:`build_reference` captures a :class:`ReferenceSnapshot`
of the training feature distribution (quantile bin edges + proportions for
PSI, a bounded random sample for KS, category frequencies for categorical
features). The snapshot is logged next to the model in MLflow, so the drift
check always compares against the data the *serving* model was trained on.

:func:`compute_drift` compares a batch of current (engineered) declarations
against the snapshot and returns a structured :class:`DriftReport`, which can
be rendered as JSON or as Prometheus text exposition format.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from fraud_detector.config import DriftConfig

__all__ = [
    "CategoricalReference",
    "DriftReport",
    "FeatureDrift",
    "NumericReference",
    "ReferenceSnapshot",
    "build_reference",
    "compute_drift",
    "population_stability_index",
]

_EPS = 1e-4
_UNSEEN = "__unseen__"


def population_stability_index(
    expected: Sequence[float] | npt.NDArray[np.float64],
    actual: Sequence[float] | npt.NDArray[np.float64],
    eps: float = _EPS,
) -> float:
    """PSI between two discrete distributions over the same bins.

    ``PSI = sum((a_i - e_i) * ln(a_i / e_i))``. Empty bins are clipped to
    ``eps`` so the log stays finite. Inputs are renormalised to sum to 1.

    Rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, >= 0.2 significant.
    """
    e = np.asarray(expected, dtype=np.float64)
    a = np.asarray(actual, dtype=np.float64)
    if e.shape != a.shape:
        raise ValueError(f"shape mismatch: expected {e.shape}, actual {a.shape}")
    if e.sum() <= 0 or a.sum() <= 0:
        raise ValueError("distributions must have positive mass")
    e = np.clip(e / e.sum(), eps, None)
    a = np.clip(a / a.sum(), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


@dataclass
class NumericReference:
    """Training-time distribution of one numeric feature."""

    edges: list[float]
    proportions: list[float]
    sample: list[float]

    def bin_counts(self, values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Count ``values`` into the reference bins (``len(edges) + 1`` bins)."""
        idx = np.searchsorted(np.asarray(self.edges), values, side="right")
        return np.bincount(idx, minlength=len(self.edges) + 1).astype(np.float64)


@dataclass
class CategoricalReference:
    """Training-time category frequencies of one categorical feature."""

    proportions: dict[str, float]


@dataclass
class ReferenceSnapshot:
    """Serializable training-time reference for drift monitoring."""

    numeric: dict[str, NumericReference]
    categorical: dict[str, CategoricalReference]
    n_rows: int
    created_at: str
    metadata: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ReferenceSnapshot:
        return cls(
            numeric={k: NumericReference(**v) for k, v in raw["numeric"].items()},
            categorical={k: CategoricalReference(**v) for k, v in raw["categorical"].items()},
            n_rows=int(raw["n_rows"]),
            created_at=str(raw["created_at"]),
            metadata={str(k): str(v) for k, v in raw.get("metadata", {}).items()},
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> ReferenceSnapshot:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class FeatureDrift:
    """Drift statistics for one feature."""

    feature: str
    kind: str  # "numeric" | "categorical"
    psi: float
    drifted: bool
    reasons: list[str]
    notes: list[str] = field(default_factory=list)
    ks_statistic: float | None = None
    ks_pvalue: float | None = None
    n_current: int = 0


@dataclass
class DriftReport:
    """Structured result of a drift check."""

    features: list[FeatureDrift]
    n_reference: int
    n_current: int
    thresholds: dict[str, float]
    generated_at: str
    missing_features: list[str] = field(default_factory=list)

    @property
    def drifted_features(self) -> list[str]:
        return [f.feature for f in self.features if f.drifted]

    @property
    def is_drifted(self) -> bool:
        return len(self.drifted_features) >= int(self.thresholds["min_drifted_features"])

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["is_drifted"] = self.is_drifted
        out["drifted_features"] = self.drifted_features
        return out

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_prometheus(self, prefix: str = "fraud_detector_drift") -> str:
        """Render as Prometheus text exposition format (e.g. for a Pushgateway
        or the node-exporter textfile collector)."""
        lines: list[str] = []

        def gauge(name: str, help_text: str, samples: list[tuple[str, float]]) -> None:
            lines.append(f"# HELP {prefix}_{name} {help_text}")
            lines.append(f"# TYPE {prefix}_{name} gauge")
            for labels, value in samples:
                lines.append(f"{prefix}_{name}{labels} {_fmt(value)}")

        gauge("psi", "Population Stability Index vs training reference.",
              [(_labels(f.feature), f.psi) for f in self.features])
        numeric = [f for f in self.features if f.ks_statistic is not None]
        gauge("ks_statistic", "Two-sample Kolmogorov-Smirnov statistic vs training reference.",
              [(_labels(f.feature), float(f.ks_statistic or 0.0)) for f in numeric])
        gauge("ks_pvalue", "Two-sample Kolmogorov-Smirnov p-value vs training reference.",
              [(_labels(f.feature), float(f.ks_pvalue if f.ks_pvalue is not None else 1.0)) for f in numeric])
        gauge("feature_drifted", "1 if the feature breaches a drift threshold.",
              [(_labels(f.feature), float(f.drifted)) for f in self.features])
        gauge("features_drifted", "Number of drifted features.", [("", float(len(self.drifted_features)))])
        gauge("detected", "1 if the report as a whole is drifted.", [("", float(self.is_drifted))])
        gauge("current_rows", "Rows in the current window.", [("", float(self.n_current))])
        return "\n".join(lines) + "\n"


def _labels(feature: str) -> str:
    escaped = feature.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'{{feature="{escaped}"}}'


def _fmt(value: float) -> str:
    if math.isnan(value):
        return "NaN"
    return repr(float(value))


def _clean_numeric(series: pd.Series) -> npt.NDArray[np.float64]:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    return np.asarray(arr[np.isfinite(arr)], dtype=np.float64)


def _sample(values: npt.NDArray[np.float64], size: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
    if len(values) <= size:
        return values
    return np.asarray(rng.choice(values, size=size, replace=False), dtype=np.float64)


def build_reference(
    df: pd.DataFrame,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str] = (),
    n_bins: int = 10,
    sample_size: int = 5000,
    random_state: int = 42,
    metadata: dict[str, str] | None = None,
) -> ReferenceSnapshot:
    """Capture the reference distribution of ``df`` (engineered training features).

    Numeric bins are reference quantiles, so every bin holds ~1/n_bins of the
    training mass; duplicate edges (discrete features) are collapsed.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2")
    rng = np.random.default_rng(random_state)

    numeric: dict[str, NumericReference] = {}
    for name in numeric_features:
        if name not in df.columns:
            continue
        values = _clean_numeric(df[name])
        if len(values) == 0:
            continue
        qs = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
        edges = np.unique(qs)
        ref = NumericReference(edges=[float(x) for x in edges], proportions=[], sample=[])
        counts = ref.bin_counts(values)
        ref.proportions = [float(x) for x in counts / counts.sum()]
        ref.sample = [float(x) for x in _sample(values, sample_size, rng)]
        numeric[name] = ref

    categorical: dict[str, CategoricalReference] = {}
    for name in categorical_features:
        if name not in df.columns:
            continue
        freqs = df[name].astype(str).value_counts(normalize=True, dropna=False)
        categorical[name] = CategoricalReference(
            proportions={str(k): float(v) for k, v in freqs.sort_index().items()}
        )

    return ReferenceSnapshot(
        numeric=numeric,
        categorical=categorical,
        n_rows=len(df),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        metadata=dict(metadata or {}),
    )


def compute_drift(
    reference: ReferenceSnapshot,
    current: pd.DataFrame,
    config: DriftConfig | None = None,
    random_state: int = 0,
) -> DriftReport:
    """Compare ``current`` (engineered features) with ``reference``."""
    cfg = config or DriftConfig()
    rng = np.random.default_rng(random_state)
    results: list[FeatureDrift] = []
    missing: list[str] = []

    for name, num_ref in reference.numeric.items():
        if name not in current.columns:
            missing.append(name)
            continue
        values = _clean_numeric(current[name])
        if len(values) == 0:
            missing.append(name)
            continue
        psi = population_stability_index(num_ref.proportions, num_ref.bin_counts(values))
        ks = stats.ks_2samp(
            np.asarray(num_ref.sample),
            _sample(values, cfg.reference_sample_size, rng),
        )
        ks_stat, ks_p = float(ks.statistic), float(ks.pvalue)
        reasons: list[str] = []
        if psi >= cfg.psi_threshold:
            reasons.append(f"psi {psi:.4f} >= {cfg.psi_threshold}")
        if ks_p < cfg.ks_pvalue_threshold and ks_stat >= cfg.ks_statistic_threshold:
            reasons.append(
                f"ks p={ks_p:.2e} < {cfg.ks_pvalue_threshold} and D={ks_stat:.4f} >= {cfg.ks_statistic_threshold}"
            )
        results.append(
            FeatureDrift(
                feature=name,
                kind="numeric",
                psi=psi,
                drifted=bool(reasons),
                reasons=reasons,
                ks_statistic=ks_stat,
                ks_pvalue=ks_p,
                n_current=int(len(values)),
            )
        )

    for name, cat_ref in reference.categorical.items():
        if name not in current.columns:
            missing.append(name)
            continue
        observed = current[name].astype(str).value_counts(dropna=False)
        categories = sorted(cat_ref.proportions)
        expected = [cat_ref.proportions[c] for c in categories] + [0.0]
        actual = [float(observed.get(c, 0)) for c in categories]
        actual.append(float(observed[~observed.index.isin(categories)].sum()))
        psi = population_stability_index(expected, actual)
        reasons = [f"psi {psi:.4f} >= {cfg.psi_threshold}"] if psi >= cfg.psi_threshold else []
        unseen = int(actual[-1])
        notes = [f"{unseen} rows in categories unseen at training ({_UNSEEN} bucket)"] if unseen else []
        results.append(
            FeatureDrift(
                feature=name,
                kind="categorical",
                psi=psi,
                drifted=bool(reasons),
                reasons=reasons,
                notes=notes,
                n_current=int(observed.sum()),
            )
        )

    return DriftReport(
        features=results,
        n_reference=reference.n_rows,
        n_current=len(current),
        thresholds={
            "psi_threshold": cfg.psi_threshold,
            "ks_pvalue_threshold": cfg.ks_pvalue_threshold,
            "ks_statistic_threshold": cfg.ks_statistic_threshold,
            "min_drifted_features": float(cfg.min_drifted_features),
        },
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        missing_features=missing,
    )
