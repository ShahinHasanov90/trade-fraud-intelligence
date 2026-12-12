"""Measure in-process latency of ``POST /predict`` (synthetic data).

Trains a model with ``config/model_config.yaml`` on deterministic synthetic
declarations (or loads ``--model-dir``), starts the FastAPI app in-process
through Starlette's ``TestClient`` (full ASGI stack: routing, pydantic
validation, rule engine, feature engineering, ensemble scoring, response
serialisation) and times sequential single-declaration requests.

    python benchmarks/bench_serving.py --output benchmarks/results/serving.json

What this does NOT include: network/TLS, uvicorn worker and event-loop
overhead under concurrency, container CPU limits. Treat the numbers as a
lower bound for one request on an idle machine, not a capacity figure.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _env import environment
from fraud_detector.config import load_config
from fraud_detector.data.synthetic import generate_declarations
from fraud_detector.training.trainer import FraudModelTrainer

REQUEST_FIELDS = [
    "declaration_id", "hs_code", "declared_value_usd", "weight_kg", "quantity",
    "origin_country", "destination_country", "importer_id", "transport_mode",
]


def _train(config_path: str, rows: int, seed: int, out_dir: Path) -> None:
    config = load_config(config_path)
    config.training.cv_folds = 0
    config.mlflow.tracking_uri = config.mlflow.registry_uri = f"sqlite:///{out_dir}/mlflow.db"
    config.mlflow.artifact_location = f"{out_dir}/mlruns"
    FraudModelTrainer(config=config).train(
        df=generate_declarations(rows, seed=seed), register=False, export_dir=out_dir / "model"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config/model_config.yaml")
    parser.add_argument("--model-dir", help="existing native model dir (skips training)")
    parser.add_argument("--train-rows", type=int, default=50_000)
    parser.add_argument("--train-seed", type=int, default=7)
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--request-seed", type=int, default=99)
    parser.add_argument("--output", help="write JSON here (default: stdout only)")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(args.model_dir) if args.model_dir else Path(tmp) / "model"
        if not args.model_dir:
            _train(args.config, args.train_rows, args.train_seed, Path(tmp))

        os.environ["FRAUD_DETECTOR_CONFIG"] = args.config
        os.environ["FRAUD_MODEL_URI"] = str(model_dir)
        from fastapi.testclient import TestClient

        from fraud_detector.api.app import app

        payloads = generate_declarations(args.requests + args.warmup, seed=args.request_seed)[REQUEST_FIELDS]
        records = payloads.to_dict(orient="records")

        timings_ms: list[float] = []
        with TestClient(app) as client:
            health = client.get("/health").json()
            if not health["model_loaded"]:
                raise SystemExit("model failed to load; refusing to benchmark rule-only scoring")
            for i, record in enumerate(records):
                start = time.perf_counter()
                response = client.post("/predict", json=record)
                elapsed = (time.perf_counter() - start) * 1000.0
                if response.status_code != 200:
                    raise SystemExit(f"request {i} failed: {response.status_code} {response.text}")
                if i >= args.warmup:
                    timings_ms.append(elapsed)

    arr = np.asarray(timings_ms)
    result = {
        "label": "in-process FastAPI TestClient, sequential, synthetic declarations",
        "endpoint": "POST /predict",
        "requests_measured": len(timings_ms),
        "warmup_requests": args.warmup,
        "model": "trained on synthetic data" if not args.model_dir else str(args.model_dir),
        "train_rows": None if args.model_dir else args.train_rows,
        "latency_ms": {
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "p99": round(float(np.percentile(arr, 99)), 2),
            "mean": round(statistics.fmean(timings_ms), 2),
            "max": round(float(arr.max()), 2),
        },
        "environment": environment(),
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
