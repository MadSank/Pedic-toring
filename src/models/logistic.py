"""Logistic Regression model with strictly train-fitted preprocessing."""

from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


class LogisticRegressionModel:
    """
    L2-regularized Logistic Regression model for Tor relay departure forecasting.
    
    STRICT LEAKAGE PREVENTION:
    All preprocessing (median imputation for NaNs, standard scaling) is encapsulated
    inside an scikit-learn Pipeline and fitted STRICTLY on training data.
    """
    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        random_seed: int = 42,
    ):
        self.C = C
        self.max_iter = max_iter
        self.random_seed = random_seed
        self.name = "logistic_regression"
        self.pipeline: Optional[Pipeline] = None
        self.feature_names_: List[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LogisticRegressionModel":
        self.feature_names_ = list(X.columns)
        
        # Identify numeric vs binary features
        binary_features = [col for col in self.feature_names_ if col.startswith("flag_")]
        numeric_features = [col for col in self.feature_names_ if col not in binary_features]

        # Numeric transformer: median imputation + standard scaling
        num_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", fill_value=0.0, keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]
        )

        # Binary transformer: passthrough (flags are already 0 or 1)
        bin_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent", fill_value=0, keep_empty_features=True)),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", num_transformer, numeric_features),
                ("bin", bin_transformer, binary_features),
            ],
            remainder="drop",
        )

        clf = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_seed,
            solver="lbfgs",
        )

        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", clf),
            ]
        )

        # Fit preprocessor and classifier strictly on training data
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Model must be fitted before predict_proba is called.")
        probs = self.pipeline.predict_proba(X)
        return probs[:, 1].astype(float)
