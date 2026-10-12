"""Baseline forecasting models for Tor relay departure prediction."""

from typing import Optional, Dict, Any
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


class StableFlagBaseline:
    """
    Stable-flag baseline (zero-parameter network heuristic).
    
    Feature: flag_stable (binary 0 or 1)
    Decision/Risk rule:
        Unstable relays (flag_stable == 0) are assigned high departure risk (1.0).
        Stable relays (flag_stable == 1) are assigned low departure risk (0.0).
        Risk score: p_hat = 1.0 - flag_stable
    """
    def __init__(self):
        self.name = "stable_flag_baseline"

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "StableFlagBaseline":
        # Zero-parameter heuristic; fitting is a no-op
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if "flag_stable" not in X.columns:
            raise KeyError("Feature 'flag_stable' missing from input features.")
        flag = X["flag_stable"].values.astype(float)
        # 1.0 if not stable, 0.0 if stable
        p_hat = np.clip(1.0 - flag, 0.0, 1.0)
        return p_hat


class SessionLengthBaseline:
    """
    Session-length baseline.
    
    Feature: session_length (consecutive hourly appearances)
    Ranking rule:
        Shorter sessions indicate higher departure risk.
        Continuous ranking score: p_hat = 1.0 / (1.0 + session_length) in (0, 1].
    Optional threshold tuning:
        Finds threshold tau on training data that maximizes PR-AUC.
        Binary decision: 1.0 if session_length < tau else 0.0.
    """
    def __init__(self, use_continuous_score: bool = True):
        self.name = "session_length_baseline"
        self.use_continuous_score = use_continuous_score
        self.tau_: float = 24.0

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "SessionLengthBaseline":
        if "session_length" not in X.columns:
            raise KeyError("Feature 'session_length' missing from training features.")
            
        if y is not None and len(y) > 0 and len(np.unique(y)) > 1:
            # Tune threshold tau on training set over candidate percentiles
            sessions = X["session_length"].values
            candidate_taus = np.unique(np.percentile(sessions, np.linspace(5, 95, 19)))
            best_tau = candidate_taus[0]
            best_score = -1.0
            
            for tau in candidate_taus:
                pred = (sessions < tau).astype(float)
                try:
                    score = average_precision_score(y, pred)
                    if score > best_score:
                        best_score = score
                        best_tau = tau
                except ValueError:
                    continue
            self.tau_ = float(best_tau)
            
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if "session_length" not in X.columns:
            raise KeyError("Feature 'session_length' missing from input features.")
        s = np.maximum(X["session_length"].values.astype(float), 0.0)
        
        if self.use_continuous_score:
            # Continuous monotonically decreasing risk score in (0, 1]
            return 1.0 / (1.0 + s)
        else:
            # Thresholded score based on fitted tau
            return (s < self.tau_).astype(float)


class Uptime7dBaseline:
    """
    Seven-day rolling uptime / availability baseline.
    
    Feature: availability_7d in [0.0, 1.0]
    Ranking rule:
        Lower recent availability indicates higher departure risk.
        Continuous ranking score: p_hat = 1.0 - availability_7d in [0.0, 1.0].
    """
    def __init__(self, use_continuous_score: bool = True):
        self.name = "uptime_7d_baseline"
        self.use_continuous_score = use_continuous_score
        self.tau_: float = 0.95

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "Uptime7dBaseline":
        if "availability_7d" not in X.columns:
            raise KeyError("Feature 'availability_7d' missing from training features.")
            
        if y is not None and len(y) > 0 and len(np.unique(y)) > 1:
            avails = X["availability_7d"].values
            candidate_taus = np.linspace(0.1, 0.99, 19)
            best_tau = candidate_taus[0]
            best_score = -1.0
            
            for tau in candidate_taus:
                pred = (avails < tau).astype(float)
                try:
                    score = average_precision_score(y, pred)
                    if score > best_score:
                        best_score = score
                        best_tau = tau
                except ValueError:
                    continue
            self.tau_ = float(best_tau)
            
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if "availability_7d" not in X.columns:
            raise KeyError("Feature 'availability_7d' missing from input features.")
        a = np.clip(X["availability_7d"].values.astype(float), 0.0, 1.0)
        
        if self.use_continuous_score:
            return 1.0 - a
        else:
            return (a < self.tau_).astype(float)
