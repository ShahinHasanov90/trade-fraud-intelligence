"""Reproduce the model-quality numbers in the README (synthetic data only).

Trains the ensemble with ``config/model_config.yaml`` on a deterministic
synthetic training set and evaluates it on an independently generated
held-out set (different seed, never seen during training or early stopping).

    python benchmarks/evaluate_synthetic.py --output benchmarks/results/evaluation.json

The data come from ``fraud_detector.data.synthetic``: a planted, partly
overlapping fraud signal. The metrics show the pipeline works end to end;
they are NOT an estimate of performance on real customs declarations.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _env import environment
from fraud_detector.config import load_config
from fraud_detector.data.synthetic import generate_declarations
from fraud_detector.training.trainer import FraudModelTrainer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="config/model_config.yaml")
    parser.add_argument("--train-rows", type=int, default=50_000)
    parser.add_argument("--test-rows", type=int, default=20_000)
    parser.add_argument("--train-seed", type=int, default=7)
    parser.add_argument("--test-seed", type=int, default=8)
    parser.add_argument("--cv-folds", type=int, default=0, help="CV is not reported; 0 skips it")
    parser.add_argument("--output", help="write JSON here (default: stdout only)")
    args = parser.parse_args()

    config = load_config(args.config)
    config.training.cv_folds = args.cv_folds
    train_df = generate_declarations(args.train_rows, seed=args.train_seed)
    test_df = generate_declarations(args.test_rows, seed=args.test_seed)

    with tempfile.TemporaryDirectory() as tmp:
        # Throwaway MLflow store so the benchmark leaves no state behind.
        config.mlflow.tracking_uri = config.mlflow.registry_uri = f"sqlite:///{tmp}/mlflow.db"
        config.mlflow.artifact_location = f"{tmp}/mlruns"
        trainer = FraudModelTrainer(config=config)
        start = time.perf_counter()
        model = trainer.train(df=train_df, register=False)
        train_seconds = time.perf_counter() - start
        heldout = trainer.evaluate(df=test_df)

    result = {
        "label": "synthetic data (fraud_detector.data.synthetic); not real customs declarations",
        "data": {
            "train_rows": args.train_rows,
            "train_seed": args.train_seed,
            "train_fraud_rate": round(float(train_df["is_fraud"].mean()), 4),
            "heldout_rows": args.test_rows,
            "heldout_seed": args.test_seed,
            "heldout_fraud_rate": round(float(test_df["is_fraud"].mean()), 4),
        },
        "model": {
            "features_used": model.feature_names,
            "decision_threshold": model.ensemble_config.fraud_threshold,
            "cv_folds": args.cv_folds,
        },
        "heldout_metrics": {k: round(v, 4) for k, v in heldout.items()},
        "internal_test_split_metrics": {k: round(v, 4) for k, v in trainer.metrics.items()},
        "train_seconds": round(train_seconds, 1),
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
