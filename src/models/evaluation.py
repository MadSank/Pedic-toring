"""Evaluation metrics and risk-decile calibration analysis."""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss


def compute_evaluation_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """
    Computes standard classification and probabilistic metrics:
    - pr_auc: Area Under the Precision-Recall Curve (Average Precision)
    - roc_auc: Area Under the ROC Curve
    - brier_score: Brier Score Loss (mean squared error of probabilities)
    - departure_prevalence: Observed positive label rate in test set

    EXPLICIT EDGE-CASE HANDLING:
    If test set contains only one class, PR-AUC and ROC-AUC are undefined (NaN).
    They are never silently replaced with fabricated numbers.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)

    if len(y_t) == 0:
        raise ValueError("Cannot evaluate metrics on an empty test set.")
    if len(y_t) != len(y_p):
        raise ValueError("y_true and y_prob must have equal length.")
    if np.isnan(y_t).any() or np.isnan(y_p).any() or np.isinf(y_t).any() or np.isinf(y_p).any():
        raise ValueError("y_true and y_prob must not contain NaN or Inf values.")

    prevalence = float(np.mean(y_t))
    brier = float(brier_score_loss(y_t, np.clip(y_p, 0.0, 1.0)))

    # If only one class present in ground truth
    unique_classes = np.unique(y_t)
    if len(unique_classes) < 2:
        return {
            "pr_auc": float(np.nan),
            "roc_auc": float(np.nan),
            "brier_score": round(brier, 5),
            "departure_prevalence": round(prevalence, 4),
        }

    # Standard metrics
    pr_auc = float(average_precision_score(y_t, y_p))
    roc_auc = float(roc_auc_score(y_t, y_p))

    return {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "brier_score": round(brier, 5),
        "departure_prevalence": round(prevalence, 4),
    }


def compute_risk_deciles(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """
    Partitions test predictions into n_bins risk deciles (D1 lowest to D10 highest).
    
    Robust to tied prediction scores (e.g. from discrete baselines) by using
    rank-based quantile partitioning.
    
    Returns
    -------
    pd.DataFrame
        Table with columns:
        - decile: Decile label (D1..D10)
        - n_samples: Count of test relays in group
        - min_predicted_risk: Minimum p_hat in decile
        - max_predicted_risk: Maximum p_hat in decile
        - mean_predicted_risk: Average p_hat in decile
        - observed_departures: Actual count of relays that departed (y=1)
        - observed_prevalence: Actual departure rate in decile
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)

    if len(y_t) == 0 or len(y_t) != len(y_p):
        raise ValueError("y_true and y_prob must be non-empty and of equal length.")
    if np.isnan(y_t).any() or np.isnan(y_p).any() or np.isinf(y_t).any() or np.isinf(y_p).any():
        raise ValueError("y_true and y_prob must not contain NaN or Inf values.")

    n_samples = len(y_t)
    actual_bins = min(n_bins, n_samples)
    
    # Use rank method="first" to cleanly handle tied scores without crashing qcut
    ranks = pd.Series(y_p).rank(method="first")
    labels = [f"D{i+1}" for i in range(actual_bins)]
    decile_groups = pd.qcut(ranks, q=actual_bins, labels=labels)

    df = pd.DataFrame({
        "y_true": y_t,
        "y_prob": y_p,
        "decile": decile_groups,
    })

    summary = df.groupby("decile", observed=False).agg(
        n_samples=("y_true", "count"),
        min_predicted_risk=("y_prob", "min"),
        max_predicted_risk=("y_prob", "max"),
        mean_predicted_risk=("y_prob", "mean"),
        observed_departures=("y_true", lambda s: int(np.sum(s == 1.0))),
        observed_prevalence=("y_true", "mean"),
    ).reset_index()

    # Round numeric columns for clean reporting
    summary["min_predicted_risk"] = summary["min_predicted_risk"].round(4)
    summary["max_predicted_risk"] = summary["max_predicted_risk"].round(4)
    summary["mean_predicted_risk"] = summary["mean_predicted_risk"].round(4)
    summary["observed_prevalence"] = summary["observed_prevalence"].round(4)

    return summary


def check_decile_monotonicity(deciles_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Evaluates whether observed departure prevalence increases with predicted risk
    across risk deciles (D1 lowest risk to D10 highest risk).
    
    Returns
    -------
    Dict[str, Any]
        - is_monotonic_increasing: bool, True if observed prevalence never decreases
        - spearman_correlation: float, Spearman rank correlation between decile index and prevalence
        - d10_d1_prevalence_ratio: float, ratio of D10 observed prevalence to D1 observed prevalence
        - prevalence_spread: float, D10 prevalence minus D1 prevalence
    """
    if deciles_df.empty or "observed_prevalence" not in deciles_df.columns:
        return {
            "is_monotonic_increasing": False,
            "spearman_correlation": float(np.nan),
            "d10_d1_prevalence_ratio": float(np.nan),
            "prevalence_spread": float(np.nan),
        }

    prev = deciles_df["observed_prevalence"].values.astype(float)
    if len(prev) < 2:
        return {
            "is_monotonic_increasing": True,
            "spearman_correlation": 1.0,
            "d10_d1_prevalence_ratio": 1.0,
            "prevalence_spread": 0.0,
        }

    diffs = np.diff(prev)
    is_monotonic = bool((diffs >= 0).all())

    from scipy.stats import spearmanr
    corr, _ = spearmanr(np.arange(len(prev)), prev)

    d1 = prev[0]
    d_top = prev[-1]

    if d1 > 0:
        ratio = float(d_top / d1)
    else:
        ratio = float(np.inf) if d_top > 0 else 1.0

    spread = float(d_top - d1)

    return {
        "is_monotonic_increasing": is_monotonic,
        "spearman_correlation": round(float(corr), 4) if not np.isnan(corr) else float(np.nan),
        "d10_d1_prevalence_ratio": round(ratio, 4) if not np.isinf(ratio) and not np.isnan(ratio) else ratio,
        "prevalence_spread": round(spread, 4),
    }
