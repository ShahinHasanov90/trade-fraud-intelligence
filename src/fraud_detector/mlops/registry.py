"""MLflow tracking / Model Registry integration.

* Tracking and registry URIs come from ``MLFLOW_TRACKING_URI`` /
  ``MLFLOW_REGISTRY_URI`` when set, otherwise from config (local sqlite).
* Models are logged as MLflow ``pyfunc`` models whose artifacts are the
  native :class:`FraudEnsemble` directory plus the drift reference snapshot.
* Versions are addressed with registry **aliases** (``champion`` /
  ``challenger`` / ``previous``) -- MLflow deprecated stages in 2.9.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import numpy.typing as npt
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.pyfunc.model import PythonModel, PythonModelContext

from fraud_detector.config import MLflowConfig
from fraud_detector.models.ensemble import FraudEnsemble
from fraud_detector.monitoring.drift import ReferenceSnapshot

__all__ = [
    "ENSEMBLE_ARTIFACT",
    "REFERENCE_ARTIFACT",
    "FraudEnsemblePyfunc",
    "LoadedModel",
    "build_model_uri",
    "configure_mlflow",
    "get_alias_version",
    "load_registered_model",
    "log_ensemble",
    "parse_alias_uri",
    "register_model_version",
    "resolve_registry_uri",
    "resolve_tracking_uri",
]

logger = logging.getLogger(__name__)

ENSEMBLE_ARTIFACT = "ensemble"
REFERENCE_ARTIFACT = "reference.json"

# Runtime requirements recorded in the MLmodel (explicit to skip slow inference).
_PIP_REQUIREMENTS = [
    "customs-fraud-detector",
    "scikit-learn>=1.3,<2",
    "xgboost>=2.0,<3",
    "pandas>=2.1,<3",
    "numpy>=1.25,<2",
    "joblib>=1.3,<2",
]


def resolve_tracking_uri(cfg: MLflowConfig) -> str:
    """``MLFLOW_TRACKING_URI`` if set, else the configured URI."""
    return os.environ.get("MLFLOW_TRACKING_URI") or cfg.tracking_uri


def resolve_registry_uri(cfg: MLflowConfig) -> str:
    """``MLFLOW_REGISTRY_URI`` if set; else the tracking URI when that came from
    the environment (a remote server hosts both); else the configured URI."""
    env_registry = os.environ.get("MLFLOW_REGISTRY_URI")
    if env_registry:
        return env_registry
    if os.environ.get("MLFLOW_TRACKING_URI"):
        return resolve_tracking_uri(cfg)
    return cfg.registry_uri or cfg.tracking_uri


def configure_mlflow(cfg: MLflowConfig, set_experiment: bool = True) -> tuple[str, str]:
    """Point the MLflow client at the resolved tracking and registry URIs.

    Returns:
        ``(tracking_uri, registry_uri)``.
    """
    tracking_uri = resolve_tracking_uri(cfg)
    registry_uri = resolve_registry_uri(cfg)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(registry_uri)
    if set_experiment:
        if cfg.artifact_location and mlflow.get_experiment_by_name(cfg.experiment_name) is None:
            mlflow.create_experiment(cfg.experiment_name, artifact_location=cfg.artifact_location)
        mlflow.set_experiment(cfg.experiment_name)
    return tracking_uri, registry_uri


def build_model_uri(name: str, alias: str) -> str:
    """``models:/<name>@<alias>``."""
    return f"models:/{name}@{alias}"


def parse_alias_uri(uri: str) -> tuple[str, str] | None:
    """``models:/<name>@<alias>`` -> ``(name, alias)``; ``None`` for other URIs."""
    prefix = "models:/"
    if not uri.startswith(prefix) or "@" not in uri:
        return None
    name, _, alias = uri[len(prefix):].rpartition("@")
    return (name, alias) if name and alias else None


class FraudEnsemblePyfunc(PythonModel):
    """``pyfunc`` wrapper so the model also works with ``mlflow models serve``.

    ``predict`` takes the engineered feature matrix and returns fraud scores.
    """

    def load_context(self, context: PythonModelContext) -> None:
        self.ensemble = FraudEnsemble.load(context.artifacts["ensemble"])

    def predict(
        self,
        context: PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> npt.NDArray[np.float64]:
        return self.ensemble.predict_proba(model_input[self.ensemble.feature_names])


def log_ensemble(
    model: FraudEnsemble,
    reference: ReferenceSnapshot | None = None,
    artifact_path: str = "model",
    input_example: pd.DataFrame | None = None,
) -> str:
    """Log ``model`` (and its drift reference) to the active MLflow run.

    Returns:
        The ``runs:/`` model URI.
    """
    signature = None
    if input_example is not None:
        from mlflow.models import infer_signature

        signature = infer_signature(input_example, model.predict_proba(input_example))

    with tempfile.TemporaryDirectory() as tmp:
        ensemble_dir = Path(tmp) / ENSEMBLE_ARTIFACT
        model.save(ensemble_dir)
        artifacts = {"ensemble": str(ensemble_dir)}
        if reference is not None:
            artifacts["reference"] = str(reference.save(Path(tmp) / REFERENCE_ARTIFACT))
        info = mlflow.pyfunc.log_model(
            artifact_path=artifact_path,
            python_model=FraudEnsemblePyfunc(),
            artifacts=artifacts,
            pip_requirements=_PIP_REQUIREMENTS,
            signature=signature,
            input_example=input_example,
        )
    return str(info.model_uri)


def register_model_version(
    model_uri: str,
    name: str,
    alias: str | None = None,
    tags: dict[str, str] | None = None,
    client: MlflowClient | None = None,
) -> ModelVersion:
    """Register ``model_uri`` as a new version of ``name`` and optionally alias it."""
    client = client or MlflowClient()
    mv = mlflow.register_model(model_uri, name, tags=tags)
    if alias:
        client.set_registered_model_alias(name, alias, mv.version)
        logger.info("Registered %s v%s with alias @%s", name, mv.version, alias)
    return mv


def get_alias_version(client: MlflowClient, name: str, alias: str) -> ModelVersion | None:
    """The version behind ``name@alias``, or ``None`` if model/alias is absent."""
    try:
        mv: ModelVersion = client.get_model_version_by_alias(name, alias)
    except MlflowException as exc:
        if exc.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE", "NOT_FOUND"):
            return None
        raise
    return mv


@dataclass
class LoadedModel:
    """A model resolved from the registry, with its drift reference."""

    model: FraudEnsemble
    reference: ReferenceSnapshot | None
    uri: str
    local_path: Path
    version: str | None = None


def load_registered_model(model_uri: str, dst_path: str | Path | None = None) -> LoadedModel:
    """Download ``model_uri`` (``models:/...``, ``runs:/...`` or a local MLflow
    model directory) and load the native ensemble and reference snapshot."""
    version: str | None = None
    alias_ref = parse_alias_uri(model_uri)
    if alias_ref is not None:
        # Pin the version first so model and reported version cannot diverge
        # if the alias moves while we download.
        mv = MlflowClient().get_model_version_by_alias(*alias_ref)
        version = str(mv.version)
        model_uri_to_fetch = f"models:/{alias_ref[0]}/{version}"
    else:
        model_uri_to_fetch = model_uri
    local = Path(model_uri_to_fetch)
    if not local.exists():
        local = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=model_uri_to_fetch, dst_path=str(dst_path) if dst_path else None
            )
        )
    artifacts_dir = local / "artifacts"
    model = FraudEnsemble.load(artifacts_dir / ENSEMBLE_ARTIFACT)
    ref_path = artifacts_dir / REFERENCE_ARTIFACT
    reference = ReferenceSnapshot.load(ref_path) if ref_path.exists() else None
    return LoadedModel(model=model, reference=reference, uri=model_uri, local_path=local, version=version)
