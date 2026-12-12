"""FastAPI application for real-time customs fraud scoring.

Exposes REST endpoints for single and batch declaration scoring, health
checks, and model metadata retrieval.

Model resolution at startup (first hit wins):

1. ``FRAUD_MODEL_URI`` env var, else ``api.model_uri`` from config, else
   ``models:/<registry.model_name>@<registry.champion_alias>``. A
   ``models:/`` / ``runs:/`` URI is resolved through the MLflow registry
   (``MLFLOW_TRACKING_URI``); a filesystem path is loaded directly.
2. Local-dev fallback: the native model directory at ``api.model_path``.

Without a model the API still answers (rule flags only, score 0.0) but
``/ready`` returns 503, so Kubernetes keeps the pod out of rotation.

With ``FRAUD_MODEL_RELOAD_SECONDS > 0`` and an alias URI, a background task
polls the registry and hot-swaps the model when the alias moves (e.g. after
``fraud-pipeline retrain`` promotes a new champion) -- no pod restart needed.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware

from fraud_detector import __version__
from fraud_detector.api.schemas import (
    BatchRequest,
    BatchResponse,
    DeclarationRequest,
    HealthResponse,
    PredictionResponse,
)
from fraud_detector.config import AppConfig, load_config
from fraud_detector.evaluation import build_feature_matrix
from fraud_detector.features.engineering import FeatureEngineer
from fraud_detector.models.ensemble import FraudEnsemble
from fraud_detector.models.rule_engine import RuleEngine

logger = logging.getLogger(__name__)

# Global state populated at startup
_model: FraudEnsemble | None = None
_rule_engine: RuleEngine | None = None
_feature_engineer: FeatureEngineer | None = None
_model_source: str | None = None
_model_version: str | None = None


def _is_registry_uri(uri: str) -> bool:
    return uri.startswith(("models:/", "runs:/"))


def _sqlite_store_missing(tracking_uri: str) -> bool:
    """True for a local ``sqlite:///path`` store whose file does not exist --
    there can be no champion, and touching it would create an empty DB."""
    prefix = "sqlite:///"
    return tracking_uri.startswith(prefix) and not Path(tracking_uri[len(prefix):]).exists()


def _model_uri(config: AppConfig) -> str:
    from fraud_detector.mlops.registry import build_model_uri

    return (
        os.environ.get("FRAUD_MODEL_URI")
        or config.api.model_uri
        or build_model_uri(config.registry.model_name, config.registry.champion_alias)
    )


def resolve_model(config: AppConfig) -> tuple[FraudEnsemble | None, str | None, str | None]:
    """Resolve the serving model (see module docstring). Never raises.

    Returns:
        ``(model, source, registry_version)``; ``registry_version`` is set
        only for ``models:/<name>@<alias>`` URIs.
    """
    from fraud_detector.mlops.registry import (
        configure_mlflow,
        load_registered_model,
        resolve_tracking_uri,
    )

    uri = _model_uri(config)
    if _is_registry_uri(uri):
        if _sqlite_store_missing(resolve_tracking_uri(config.mlflow)):
            logger.warning("No local MLflow store at %s; skipping registry.", resolve_tracking_uri(config.mlflow))
        else:
            try:
                configure_mlflow(config.mlflow, set_experiment=False)
                loaded = load_registered_model(uri)
                return loaded.model, uri, loaded.version
            except Exception:
                logger.warning("Could not load %s from the MLflow registry.", uri, exc_info=True)
    else:
        path = Path(uri)
        try:
            if (path / "MLmodel").exists():
                return load_registered_model(str(path)).model, str(path), None
            return FraudEnsemble.load(path), str(path), None
        except Exception:
            logger.warning("Could not load model from %s.", path, exc_info=True)

    fallback = Path(config.api.model_path)
    if fallback.exists():
        try:
            logger.info("Falling back to local model directory %s", fallback)
            return FraudEnsemble.load(fallback), str(fallback), None
        except Exception:
            logger.warning("Failed to load model from %s", fallback, exc_info=True)
    logger.warning("No model available. API will run without ML scoring.")
    return None, None, None


async def _watch_alias(uri: str, interval: float) -> None:
    """Poll the registry; hot-swap the model when the alias points elsewhere."""
    global _model, _model_source, _model_version
    from mlflow import MlflowClient

    from fraud_detector.mlops.registry import load_registered_model, parse_alias_uri

    alias_ref = parse_alias_uri(uri)
    if alias_ref is None:
        return
    while True:
        await asyncio.sleep(interval)
        try:
            mv = await asyncio.to_thread(MlflowClient().get_model_version_by_alias, *alias_ref)
            if str(mv.version) == _model_version:
                continue
            loaded = await asyncio.to_thread(load_registered_model, uri)
            # Single reference assignment: in-flight requests keep the old object.
            _model, _model_source, _model_version = loaded.model, uri, loaded.version
            logger.info("Reloaded %s -> version %s", uri, loaded.version)
        except Exception:
            logger.warning("Model reload check for %s failed.", uri, exc_info=True)


def _risk_level(score: float) -> str:
    """Map a fraud score to a human-readable risk category."""
    if score >= 0.8:
        return "critical"
    if score >= 0.5:
        return "high"
    if score >= 0.3:
        return "medium"
    return "low"


def _score_declaration(
    declaration: DeclarationRequest,
) -> PredictionResponse:
    """Score a single declaration through the full pipeline."""
    model = _model  # one snapshot per request; a reload may swap the global
    decl_dict: dict[str, Any] = declaration.model_dump()

    # Rule engine screening
    rule_flags: list[str] = []
    if _rule_engine is not None:
        screening = _rule_engine.screen(decl_dict)
        rule_flags = screening.fired_rules

    # Feature engineering
    df = pd.DataFrame([decl_dict])
    if _feature_engineer is not None:
        df = _feature_engineer.transform(df)

    # ML scoring -- exactly the features the model was trained on
    if model is not None and model.is_fitted:
        X = build_feature_matrix(model, df, engineered=True)
        fraud_score = float(model.predict_proba(X)[0])
    else:
        # Fallback to rule score only
        fraud_score = 0.0

    threshold = 0.5
    if model is not None:
        threshold = model.ensemble_config.fraud_threshold

    return PredictionResponse(
        declaration_id=declaration.declaration_id,
        fraud_score=round(fraud_score, 4),
        is_flagged=fraud_score >= threshold,
        risk_level=_risk_level(fraud_score),
        rule_flags=rule_flags,
        top_features=[],  # SHAP explanations omitted for latency
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load model and configuration at startup."""
    global _model, _rule_engine, _feature_engineer, _model_source, _model_version

    config = load_config()
    _rule_engine = RuleEngine(config=config.rule_engine)
    _feature_engineer = FeatureEngineer()
    _model, _model_source, _model_version = resolve_model(config)
    if _model is not None:
        logger.info("Model loaded from %s (version %s)", _model_source, _model_version)

    watcher: asyncio.Task[None] | None = None
    interval = float(os.environ.get("FRAUD_MODEL_RELOAD_SECONDS", "0") or 0)
    uri = _model_uri(config)
    if interval > 0 and _is_registry_uri(uri):
        watcher = asyncio.create_task(_watch_alias(uri, interval))

    yield

    if watcher is not None:
        watcher.cancel()

    # Cleanup (if needed)
    logger.info("Shutting down fraud detection API.")


app = FastAPI(
    title="Customs Fraud Detector",
    description="ML-powered fraud detection for customs trade declarations.",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    """Return the health status of the API."""
    return HealthResponse(
        status="ok",
        version=__version__,
        model_loaded=_model is not None and _model.is_fitted,
        model_source=_model_source,
        model_version=_model_version,
    )


@app.get("/ready", response_model=HealthResponse, tags=["system"])
async def readiness(response: Response) -> HealthResponse:
    """Readiness: 200 only when a model is loaded (503 otherwise)."""
    loaded = _model is not None and _model.is_fitted
    if not loaded:
        response.status_code = 503
    return HealthResponse(
        status="ok" if loaded else "no_model",
        version=__version__,
        model_loaded=loaded,
        model_source=_model_source,
        model_version=_model_version,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["scoring"])
async def predict(declaration: DeclarationRequest) -> PredictionResponse:
    """Score a single customs declaration for fraud risk."""
    start = time.perf_counter()
    try:
        response = _score_declaration(declaration)
    except Exception as exc:
        logger.error("Scoring failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal scoring error.") from exc
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "Scored %s in %.1f ms (score=%.3f)",
        declaration.declaration_id,
        elapsed_ms,
        response.fraud_score,
    )
    return response


@app.post("/predict/batch", response_model=BatchResponse, tags=["scoring"])
async def predict_batch(batch: BatchRequest) -> BatchResponse:
    """Score a batch of customs declarations."""
    predictions = [_score_declaration(d) for d in batch.declarations]
    flagged = sum(1 for p in predictions if p.is_flagged)
    return BatchResponse(
        predictions=predictions,
        total=len(predictions),
        flagged=flagged,
    )


def main() -> None:
    """Entry point for running the API server."""
    import uvicorn

    config = load_config()
    uvicorn.run(
        "fraud_detector.api.app:app",
        host=config.api.host,
        port=config.api.port,
        log_level=config.api.log_level,
        reload=False,
    )


if __name__ == "__main__":
    main()
