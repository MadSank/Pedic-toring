"""Model training and evaluation pipeline for Tor relay departure forecasting."""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
import joblib

from src.models.splitter import chronological_train_test_split, SplitMetadata
from src.models.baselines import StableFlagBaseline, SessionLengthBaseline, Uptime7dBaseline
from src.models.logistic import LogisticRegressionModel
from src.models.gradient_boosting import HistGradientBoostingModel
from src.models.evaluation import (
    compute_evaluation_metrics,
    compute_risk_deciles,
    check_decile_monotonicity,
)

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "session_length",
    "time_since_first_seen",
    "restart_count",
    "availability_7d",
    "bw",
    "bw_delta_24h",
    "bw_relative_delta_24h",
    "flag_stable",
    "flag_guard",
    "flag_exit",
    "flag_fast",
    "flag_running",
    "flag_valid",
]


@dataclass
class ModelResult:
    model_name: str
    horizon: int
    metrics: Dict[str, float]
    risk_deciles: List[Dict[str, Any]]
    test_predictions: np.ndarray


@dataclass
class HorizonExperimentResult:
    horizon: int
    split_metadata: SplitMetadata
    models: Dict[str, ModelResult]
    dataset_identity: str = "unspecified"
    metadata: Optional[Dict[str, Any]] = None

    def to_summary_table(self) -> pd.DataFrame:
        records = []
        for name, m_res in self.models.items():
            row = {"model": name, "horizon": self.horizon, "dataset": self.dataset_identity, **m_res.metrics}
            records.append(row)
        return pd.DataFrame(records)


def train_and_evaluate_horizon(
    feature_matrix: pd.DataFrame,
    horizon: int,
    train_fraction: float = 0.6,
    random_seed: int = 42,
    results_dir: Optional[Path] = Path("results"),
    save_artifacts: bool = True,
) -> HorizonExperimentResult:
    """
    Trains all forecasting models and baselines for a specific prediction horizon H in {6, 24}.

    STRICT METHODOLOGICAL ENFORCEMENT:
    1. Preprocessing and calibration fitted strictly on X_train.
    2. Chronological gap of H hours strictly enforced.
    3. Boundary censored observations excluded from evaluation.
    4. Evaluates PR-AUC, ROC-AUC, Brier score, and 10 risk deciles.
    5. Persists complete experiment metadata (split boundaries, hyperparameters,
       monotonicity checks, dataset identity) for full reproducibility.
    """
    logger.info(f"Running model training and evaluation for H={horizon}h...")

    # Identify dataset source
    if "data_source" in feature_matrix.columns and not feature_matrix["data_source"].empty:
        dataset_identity = str(feature_matrix["data_source"].iloc[0])
    else:
        dataset_identity = "unspecified"

    # 1. Chronological split
    train_df, test_df, split_meta = chronological_train_test_split(
        feature_matrix,
        horizon=horizon,
        train_fraction=train_fraction,
    )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[f"label_{horizon}h"].values.astype(float)

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[f"label_{horizon}h"].values.astype(float)
    del train_df, test_df

    logger.info(
        f"H={horizon}h ({dataset_identity}): Train samples={len(X_train):,}, Test samples={len(X_test):,}, "
        f"Prevalence: train={split_meta.train_prevalence:.2%}, test={split_meta.test_prevalence:.2%}"
    )

    # 2. Define models and baselines
    candidate_models = {
        "hist_gradient_boosting": HistGradientBoostingModel(random_seed=random_seed),
        "logistic_regression": LogisticRegressionModel(random_seed=random_seed),
        "stable_flag_baseline": StableFlagBaseline(),
        "session_length_baseline": SessionLengthBaseline(use_continuous_score=True),
        "uptime_7d_baseline": Uptime7dBaseline(use_continuous_score=True),
    }

    model_results: Dict[str, ModelResult] = {}
    monotonicity_results: Dict[str, Dict[str, Any]] = {}

    for name, model in candidate_models.items():
        logger.info(f"Fitting and evaluating {name} (H={horizon}h)...")
        # Fit strictly on train
        model.fit(X_train, y_train)

        # Predict test probabilities
        y_prob = model.predict_proba(X_test)

        # Evaluation metrics
        metrics = compute_evaluation_metrics(y_test, y_prob)
        deciles_df = compute_risk_deciles(y_test, y_prob, n_bins=10)
        mono_check = check_decile_monotonicity(deciles_df)
        monotonicity_results[name] = mono_check

        logger.info(
            f"  {name} -> PR-AUC: {metrics['pr_auc']}, ROC-AUC: {metrics['roc_auc']}, "
            f"Brier: {metrics['brier_score']}, MonoCorr: {mono_check['spearman_correlation']}"
        )

        model_results[name] = ModelResult(
            model_name=name,
            horizon=horizon,
            metrics=metrics,
            risk_deciles=deciles_df.to_dict(orient="records"),
            test_predictions=y_prob,
        )

        # 3. Persistence
        if save_artifacts and results_dir is not None:
            models_dir = results_dir / "models"
            tables_dir = results_dir / "tables"
            models_dir.mkdir(parents=True, exist_ok=True)
            tables_dir.mkdir(parents=True, exist_ok=True)

            # Save model object
            model_path = models_dir / f"{name}_{horizon}h.joblib"
            joblib.dump(model, model_path)

            # Save deciles CSV
            deciles_path = tables_dir / f"deciles_{name}_{horizon}h.csv"
            deciles_df.to_csv(deciles_path, index=False)

    experiment_metadata = {
        "dataset_identity": dataset_identity,
        "horizon": horizon,
        "random_seed": random_seed,
        "train_fraction": train_fraction,
        "feature_columns": FEATURE_COLUMNS,
        "model_hyperparameters": {
            "hist_gradient_boosting": {
                "max_iter": 200,
                "max_depth": 6,
                "learning_rate": 0.1,
                "random_seed": random_seed,
            },
            "logistic_regression": {
                "C": 1.0,
                "max_iter": 1000,
                "random_seed": random_seed,
                "solver": "lbfgs",
                "preprocessing": "SimpleImputer(median) + StandardScaler() on train only",
            },
            "stable_flag_baseline": {
                "feature": "flag_stable",
                "score": "p_hat = 1.0 - flag_stable",
                "rule": "unstable=1.0, stable=0.0",
            },
            "session_length_baseline": {
                "feature": "session_length",
                "score": "p_hat = 1.0 / (1.0 + session_length)",
                "rule": "shorter session -> higher departure risk",
            },
            "uptime_7d_baseline": {
                "feature": "availability_7d",
                "score": "p_hat = 1.0 - availability_7d",
                "rule": "lower 7-day uptime -> higher departure risk",
            },
        },
        "split_boundaries": split_meta.to_dict(),
        "evaluation_metrics": {
            name: m_res.metrics for name, m_res in model_results.items()
        },
        "decile_monotonicity": monotonicity_results,
        "execution_timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    }

    exp_result = HorizonExperimentResult(
        horizon=horizon,
        split_metadata=split_meta,
        models=model_results,
        dataset_identity=dataset_identity,
        metadata=experiment_metadata,
    )

    # Save summary table, split metadata, and complete experiment metadata
    if save_artifacts and results_dir is not None:
        tables_dir = results_dir / "tables"
        summary_df = exp_result.to_summary_table()
        summary_df.to_csv(tables_dir / f"metrics_summary_{horizon}h.csv", index=False)

        with open(tables_dir / f"split_metadata_{horizon}h.json", "w", encoding="utf-8") as f:
            json.dump(split_meta.to_dict(), f, indent=2)

        with open(tables_dir / f"experiment_metadata_{horizon}h.json", "w", encoding="utf-8") as f:
            json.dump(experiment_metadata, f, indent=2)

    return exp_result
