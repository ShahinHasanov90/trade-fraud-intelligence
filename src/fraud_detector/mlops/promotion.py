"""Champion/challenger promotion gate.

The decision is a pure function of two held-out scores so it can be tested
without MLflow; :func:`promote` applies it to the registry by moving aliases.
Both models must be scored on the *same* held-out rows -- comparing metrics
logged by different training runs on different test splits is meaningless.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from typing import Any

from mlflow import MlflowClient

from fraud_detector.config import RegistryConfig
from fraud_detector.evaluation import SUPPORTED_METRICS
from fraud_detector.mlops.registry import get_alias_version

__all__ = ["PromotionDecision", "decide_promotion", "promote"]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PromotionDecision:
    """Outcome of comparing a challenger with the current champion."""

    promote: bool
    reason: str
    metric: str
    challenger_score: float
    champion_score: float | None
    min_improvement: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decide_promotion(
    challenger_score: float,
    champion_score: float | None,
    metric: str = "avg_precision",
    min_improvement: float = 0.0,
) -> PromotionDecision:
    """Promote only if the challenger *strictly* beats the champion by more
    than ``min_improvement`` on a higher-is-better ``metric``.

    With no champion (first deployment) a valid challenger is promoted.
    A NaN challenger score is never promoted; a NaN champion score is
    treated as "no usable champion".
    """
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f"Unsupported metric {metric!r}; choose from {SUPPORTED_METRICS}")
    if min_improvement < 0:
        raise ValueError("min_improvement must be >= 0")

    def decision(promote: bool, reason: str) -> PromotionDecision:
        return PromotionDecision(
            promote=promote,
            reason=reason,
            metric=metric,
            challenger_score=challenger_score,
            champion_score=champion_score,
            min_improvement=min_improvement,
        )

    if math.isnan(challenger_score):
        return decision(False, f"challenger {metric} is NaN")
    if champion_score is None or math.isnan(champion_score):
        return decision(True, "no usable champion; promoting first valid challenger")
    delta = challenger_score - champion_score
    if delta > min_improvement:
        return decision(
            True,
            f"challenger {metric} {challenger_score:.4f} beats champion {champion_score:.4f} "
            f"by {delta:+.4f} (> {min_improvement})",
        )
    return decision(
        False,
        f"challenger {metric} {challenger_score:.4f} does not beat champion {champion_score:.4f} "
        f"by more than {min_improvement} (delta {delta:+.4f})",
    )


def promote(
    client: MlflowClient,
    registry: RegistryConfig,
    version: str,
) -> str | None:
    """Point ``@champion`` at ``version``; the replaced champion becomes ``@previous``.

    Returns:
        The previous champion version, if any.
    """
    name = registry.model_name
    current = get_alias_version(client, name, registry.champion_alias)
    previous: str | None = None
    if current is not None and str(current.version) != str(version):
        previous = str(current.version)
        client.set_registered_model_alias(name, registry.previous_alias, previous)
    client.set_registered_model_alias(name, registry.champion_alias, str(version))
    logger.info(
        "Promoted %s v%s to @%s (previous champion: %s)",
        name,
        version,
        registry.champion_alias,
        previous,
    )
    return previous
