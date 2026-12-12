"""Model training pipeline with MLflow experiment tracking.

Orchestrates data loading, feature engineering, model training, evaluation,
and artifact persistence -- with full experiment tracking via MLflow. Each
trained model is logged together with a drift reference snapshot and
registered in the MLflow Model Registry under the ``challenger`` alias;
promotion to ``champion`` is gated by :mod:`fraud_detector.mlops.retrain`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from fraud_detector.config import AppConfig, load_config
from fraud_detector.evaluation import classification_metrics
from fraud_detector.features.engineering import FeatureEngineer
from fraud_detector.features.selection import FeatureSelector
from fraud_detector.mlops.registry import configure_mlflow, log_ensemble, register_model_version
from fraud_detector.models.ensemble import FraudEnsemble
from fraud_detector.monitoring.drift import ReferenceSnapshot, build_reference

logger = logging.getLogger(__name__)


class FraudModelTrainer:
    """End-to-end training pipeline for the customs fraud detection model.

    Handles data splitting, feature engineering, model training with
    cross-validation, evaluation, and MLflow experiment logging.

    Args:
        config_path: Path to the YAML configuration file.
        config: Pre-loaded ``AppConfig`` (takes precedence over config_path).
    """

    def __init__(
        self,
        config_path: str | Path | None = None,
        config: AppConfig | None = None,
    ) -> None:
        self.config = config or load_config(config_path)
        self.feature_engineer = FeatureEngineer()
        self.feature_selector = FeatureSelector()
        self.model: FraudEnsemble | None = None
        self.reference: ReferenceSnapshot | None = None
        self.run_id: str | None = None
        self.model_uri: str | None = None
        self.registered_version: str | None = None
        self._metrics: dict[str, float] = {}

        # Configure MLflow (MLFLOW_TRACKING_URI / MLFLOW_REGISTRY_URI override config)
        configure_mlflow(self.config.mlflow)

    def train(
        self,
        data_path: str | Path | None = None,
        df: pd.DataFrame | None = None,
        register: bool | None = None,
        export_dir: str | Path | None = None,
    ) -> FraudEnsemble:
        """Train the fraud detection ensemble.

        Either ``data_path`` or ``df`` must be provided.

        Args:
            data_path: Path to a Parquet file containing labeled declarations.
            df: Pre-loaded DataFrame of labeled declarations.
            register: Register the logged model in the Model Registry under
                the challenger alias. Defaults to
                ``config.registry.register_on_train`` (requires ``log_models``).
            export_dir: Optional local directory to also save the native
                model and ``reference.json`` to (local-dev serving fallback).

        Returns:
            The fitted ``FraudEnsemble`` model.
        """
        if df is None:
            if data_path is None:
                raise ValueError("Provide either data_path or df.")
            data_path = Path(data_path)
            logger.info("Loading data from %s", data_path)
            df = pd.read_parquet(data_path)

        logger.info("Training data shape: %s", df.shape)
        df = df.reset_index(drop=True)

        # Feature engineering
        df = self.feature_engineer.transform(df)

        # Separate features and target
        target_col = "is_fraud"
        engineered = df
        feature_cols = self.feature_engineer.get_feature_columns()
        available_cols = [c for c in feature_cols if c in df.columns]

        X = df[available_cols].select_dtypes(include=[np.number])
        y = df[target_col].astype(int)

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.training.test_size,
            stratify=y if self.config.training.stratify else None,
            random_state=self.config.training.random_state,
        )

        logger.info(
            "Split: train=%d, test=%d, fraud_rate=%.3f",
            len(X_train),
            len(X_test),
            y_train.mean(),
        )

        # Feature selection
        self.feature_selector.fit(X_train, y=y_train)
        X_train = self.feature_selector.transform(X_train)
        X_test = self.feature_selector.transform(X_test)

        # Train the ensemble
        self.model = FraudEnsemble(
            iso_config=self.config.isolation_forest,
            xgb_config=self.config.xgboost,
            ensemble_config=self.config.ensemble,
        )

        with mlflow.start_run() as run:
            logger.info("MLflow run: %s", run.info.run_id)

            # Log parameters
            mlflow.log_params(self.model.get_params())
            mlflow.log_param("n_features", X_train.shape[1])
            mlflow.log_param("n_train_samples", len(X_train))
            mlflow.log_param("n_test_samples", len(X_test))
            mlflow.log_param("fraud_prevalence", float(y_train.mean()))

            # Fit
            self.model.fit(
                X_train,
                y_train,
                eval_set=[(np.asarray(X_test), np.asarray(y_test))],
            )

            # Evaluate
            self._metrics = self._evaluate(X_test, y_test)
            mlflow.log_metrics(self._metrics)

            # Cross-validation (skipped when cv_folds < 2)
            if self.config.training.cv_folds >= 2:
                cv_scores = self._cross_validate(X, y)
                mlflow.log_metric("cv_f1_mean", float(np.mean(cv_scores)))
                mlflow.log_metric("cv_f1_std", float(np.std(cv_scores)))

            # Drift reference: training-time distribution of the model inputs
            self.reference = build_reference(
                engineered.loc[X_train.index],
                numeric_features=list(X_train.columns),
                categorical_features=self.config.drift.categorical_features,
                n_bins=self.config.drift.n_bins,
                sample_size=self.config.drift.reference_sample_size,
                random_state=self.config.training.random_state,
                metadata={"run_id": run.info.run_id},
            )
            self.run_id = run.info.run_id

            # Log model artifact (+ reference) and register as challenger
            if self.config.mlflow.log_models:
                self.model_uri = log_ensemble(
                    self.model, self.reference, input_example=X_train.head(5)
                )
                if register is None:
                    register = self.config.registry.register_on_train
                if register:
                    mv = register_model_version(
                        self.model_uri,
                        self.config.registry.model_name,
                        alias=self.config.registry.challenger_alias,
                        tags={f"test_{k}": f"{v:.6f}" for k, v in self._metrics.items()},
                    )
                    self.registered_version = str(mv.version)

            logger.info("Training complete. Metrics: %s", self._metrics)

        if export_dir is not None:
            export_path = Path(export_dir)
            self.model.save(export_path)
            self.reference.save(export_path / "reference.json")
            logger.info("Exported model to %s", export_path)

        return self.model

    def evaluate(
        self,
        data_path: str | Path | None = None,
        df: pd.DataFrame | None = None,
    ) -> dict[str, float]:
        """Evaluate the trained model on a held-out dataset.

        Args:
            data_path: Path to evaluation Parquet file.
            df: Pre-loaded evaluation DataFrame.

        Returns:
            Dictionary of evaluation metrics.
        """
        if self.model is None or not self.model.is_fitted:
            raise RuntimeError("Model has not been trained. Call train() first.")

        if df is None:
            if data_path is None:
                raise ValueError("Provide either data_path or df.")
            df = pd.read_parquet(Path(data_path))

        df = self.feature_engineer.transform(df)
        feature_cols = self.feature_selector.selected_features
        X = df[feature_cols]
        y = df["is_fraud"].astype(int)

        return self._evaluate(X, y)

    def _evaluate(
        self, X: pd.DataFrame | npt.NDArray[Any], y: npt.NDArray[Any] | pd.Series
    ) -> dict[str, float]:
        """Compute evaluation metrics."""
        if self.model is None:
            raise RuntimeError("Model has not been trained. Call train() first.")
        metrics = classification_metrics(
            np.asarray(y),
            self.model.predict_proba(X),
            self.model.ensemble_config.fraud_threshold,
        )

        logger.info(
            "Evaluation -- P=%.3f R=%.3f F1=%.3f AUC=%.3f AP=%.3f",
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
            metrics["roc_auc"],
            metrics["avg_precision"],
        )
        return metrics

    def _cross_validate(
        self, X: pd.DataFrame, y: pd.Series
    ) -> list[float]:
        """Run stratified k-fold cross-validation and return F1 scores."""
        skf = StratifiedKFold(
            n_splits=self.config.training.cv_folds,
            shuffle=True,
            random_state=self.config.training.random_state,
        )

        fold_scores: list[float] = []
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            fold_model = FraudEnsemble(
                iso_config=self.config.isolation_forest,
                xgb_config=self.config.xgboost,
                ensemble_config=self.config.ensemble,
            )
            fold_model.fit(X_tr, y_tr)
            y_pred = fold_model.predict(X_val)
            score = float(f1_score(y_val, y_pred, zero_division=0))
            fold_scores.append(score)

            logger.info("CV fold %d/%d: F1=%.3f", fold_idx + 1, self.config.training.cv_folds, score)

        logger.info(
            "CV F1: mean=%.3f, std=%.3f",
            np.mean(fold_scores),
            np.std(fold_scores),
        )
        return fold_scores

    @property
    def metrics(self) -> dict[str, float]:
        """Most recent evaluation metrics."""
        return self._metrics
