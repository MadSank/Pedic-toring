"""Machine learning models, baselines, evaluation, and chronological dataset splitting."""

from src.models.splitter import chronological_train_test_split, SplitMetadata
from src.models.baselines import StableFlagBaseline, SessionLengthBaseline, Uptime7dBaseline
from src.models.logistic import LogisticRegressionModel
from src.models.gradient_boosting import HistGradientBoostingModel
from src.models.evaluation import (
    compute_evaluation_metrics,
    compute_risk_deciles,
    check_decile_monotonicity,
)
from src.models.trainer import train_and_evaluate_horizon, HorizonExperimentResult, FEATURE_COLUMNS

__all__ = [
    "chronological_train_test_split",
    "SplitMetadata",
    "StableFlagBaseline",
    "SessionLengthBaseline",
    "Uptime7dBaseline",
    "LogisticRegressionModel",
    "HistGradientBoostingModel",
    "compute_evaluation_metrics",
    "compute_risk_deciles",
    "check_decile_monotonicity",
    "train_and_evaluate_horizon",
    "HorizonExperimentResult",
    "FEATURE_COLUMNS",
]
