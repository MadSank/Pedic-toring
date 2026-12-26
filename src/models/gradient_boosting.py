"""Histogram-based Gradient Boosting model for Tor relay departure forecasting."""

from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


class HistGradientBoostingModel:
    """
    Histogram-based Gradient Boosting model for Tor relay departure forecasting.
    
    Natively supports missing values (e.g. NaN in 24h bandwidth deltas) without
    requiring imputation or feature scaling.
    """
    def __init__(
        self,
        max_iter: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        min_samples_leaf: int = 20,
        random_seed: int = 42,
    ):
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self.random_seed = random_seed
        self.name = "hist_gradient_boosting"
        self.model: Optional[HistGradientBoostingClassifier] = None
        self.feature_names_: List[str] = []
        self.all_nan_cols_: List[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "HistGradientBoostingModel":
        self.feature_names_ = list(X.columns)
        
        # Check for columns that are 100% NaN in the training set
        self.all_nan_cols_ = [col for col in self.feature_names_ if X[col].isna().all()]
        X_work = X.copy() if self.all_nan_cols_ else X
        for col in self.all_nan_cols_:
            X_work[col] = 0.0

        # Adjust min_samples_leaf if training set is small (e.g. unit tests)
        effective_leaf = min(self.min_samples_leaf, max(2, len(X) // 4))

        self.model = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_samples_leaf=effective_leaf,
            random_state=self.random_seed,
        )
        self.model.fit(X_work, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model must be fitted before predict_proba is called.")
        X_work = X.copy() if self.all_nan_cols_ else X
        for col in self.all_nan_cols_:
            X_work[col] = 0.0
        probs = self.model.predict_proba(X_work)
        return probs[:, 1].astype(float)
