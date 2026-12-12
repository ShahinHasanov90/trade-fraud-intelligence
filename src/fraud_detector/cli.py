"""Command-line entry point for the MLOps pipeline.

Usage (``fraud-pipeline`` console script or ``python -m fraud_detector``)::

    fraud-pipeline generate-data --rows 50000 --seed 7 --out data/train.parquet
    fraud-pipeline train --data data/train.parquet --export-dir artifacts/model_latest
    fraud-pipeline drift-check --current data/current.parquet --format prometheus
    fraud-pipeline retrain --trigger drift --data data/train.parquet --current data/current.parquet
    fraud-pipeline serve

Exit codes: 0 success; 3 drift detected with ``drift-check --fail-on-drift``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from fraud_detector.config import AppConfig, load_config
from fraud_detector.data.io import load_frame, save_frame
from fraud_detector.data.synthetic import generate_declarations

__all__ = ["EXIT_DRIFT", "main"]

EXIT_DRIFT = 3
logger = logging.getLogger("fraud_detector.cli")


def _write(text: str, output: str | None) -> None:
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")


def _cmd_generate(args: argparse.Namespace, _: AppConfig) -> int:
    df = generate_declarations(
        args.rows,
        seed=args.seed,
        fraud_rate=args.fraud_rate,
        value_scale=args.value_scale,
        weight_scale=args.weight_scale,
    )
    path = save_frame(df, args.out)
    logger.info("Wrote %d rows (fraud rate %.4f) to %s", len(df), df["is_fraud"].mean(), path)
    return 0


def _cmd_train(args: argparse.Namespace, config: AppConfig) -> int:
    from fraud_detector.training.trainer import FraudModelTrainer

    trainer = FraudModelTrainer(config=config)
    trainer.train(df=load_frame(args.data), register=not args.no_register, export_dir=args.export_dir)
    _write(
        json.dumps(
            {
                "run_id": trainer.run_id,
                "model_uri": trainer.model_uri,
                "registered_version": trainer.registered_version,
                "alias": config.registry.challenger_alias if trainer.registered_version else None,
                "test_metrics": trainer.metrics,
            },
            indent=2,
        ),
        args.output,
    )
    return 0


def _cmd_drift(args: argparse.Namespace, config: AppConfig) -> int:
    from fraud_detector.features.engineering import FeatureEngineer
    from fraud_detector.monitoring.drift import ReferenceSnapshot, compute_drift

    if args.reference:
        reference = ReferenceSnapshot.load(args.reference)
    else:
        from fraud_detector.mlops.registry import build_model_uri, configure_mlflow, load_registered_model

        configure_mlflow(config.mlflow, set_experiment=False)
        uri = args.model_uri or build_model_uri(config.registry.model_name, config.registry.champion_alias)
        loaded = load_registered_model(uri)
        if loaded.reference is None:
            raise SystemExit(f"{uri} has no drift reference snapshot")
        reference = loaded.reference

    current = FeatureEngineer().transform(load_frame(args.current))
    report = compute_drift(reference, current, config.drift)
    _write(report.to_prometheus() if args.format == "prometheus" else report.to_json(), args.output)
    if report.is_drifted:
        logger.warning("Drift detected in: %s", ", ".join(report.drifted_features))
    return EXIT_DRIFT if (args.fail_on_drift and report.is_drifted) else 0


def _cmd_retrain(args: argparse.Namespace, config: AppConfig) -> int:
    from fraud_detector.mlops.retrain import Trigger, run_retrain

    current = load_frame(args.current) if args.current else None
    result = run_retrain(config, load_frame(args.data), trigger=cast(Trigger, args.trigger), current=current)
    _write(json.dumps(result.to_dict(), indent=2, default=str), args.output)
    return 0


def _cmd_serve(args: argparse.Namespace, config: AppConfig) -> int:
    import uvicorn

    uvicorn.run(
        "fraud_detector.api.app:app",
        host=args.host or config.api.host,
        port=args.port or config.api.port,
        log_level=config.api.log_level,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fraud-pipeline", description=__doc__.split("\n")[0])
    parser.add_argument("--config", help="YAML config (default: $FRAUD_DETECTOR_CONFIG or config/model_config.yaml)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate-data", help="write deterministic synthetic declarations")
    g.add_argument("--rows", type=int, default=50_000)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--fraud-rate", type=float, default=0.03)
    g.add_argument("--value-scale", type=float, default=1.0, help="drift knob: multiply declared values")
    g.add_argument("--weight-scale", type=float, default=1.0, help="drift knob: multiply unit weights")
    g.add_argument("--out", required=True, help=".parquet or .csv")
    g.set_defaults(func=_cmd_generate)

    t = sub.add_parser("train", help="train, log to MLflow, register as @challenger")
    t.add_argument("--data", required=True, help="labeled declarations (.parquet/.csv)")
    t.add_argument("--export-dir", help="also save the native model + reference.json here")
    t.add_argument("--no-register", action="store_true", help="log the run but do not register")
    t.add_argument("--output", help="write the JSON summary here instead of stdout")
    t.set_defaults(func=_cmd_train)

    d = sub.add_parser("drift-check", help="PSI/KS drift of current data vs training reference")
    d.add_argument("--current", required=True, help="recent declarations (.parquet/.csv)")
    src = d.add_mutually_exclusive_group()
    src.add_argument("--reference", help="reference.json (default: from the champion in the registry)")
    src.add_argument("--model-uri", help="registry model URI holding the reference (default @champion)")
    d.add_argument("--format", choices=("json", "prometheus"), default="json")
    d.add_argument("--output", help="write the report here instead of stdout")
    d.add_argument("--fail-on-drift", action="store_true", help=f"exit {EXIT_DRIFT} when drift is detected")
    d.set_defaults(func=_cmd_drift)

    r = sub.add_parser("retrain", help="train challenger, compare on holdout, promote if better")
    r.add_argument("--trigger", choices=("drift", "schedule", "manual"), default="manual")
    r.add_argument("--data", required=True, help="labeled declarations for training + holdout")
    r.add_argument("--current", help="recent declarations for the drift gate (trigger=drift)")
    r.add_argument("--output", help="write the JSON result here instead of stdout")
    r.set_defaults(func=_cmd_retrain)

    s = sub.add_parser("serve", help="run the FastAPI scoring service")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.set_defaults(func=_cmd_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    config = load_config(args.config)
    code: int = args.func(args, config)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
