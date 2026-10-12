"""Deterministic unit tests for baseline forecasting heuristics and scoring rules."""

import numpy as np
import pandas as pd
import pytest

from src.models.baselines import (
    StableFlagBaseline,
    SessionLengthBaseline,
    Uptime7dBaseline,
)


def test_stable_flag_baseline_deterministic_scoring():
    # 3 relays: unstable, stable, unstable
    X = pd.DataFrame({"flag_stable": [0, 1, 0]})
    baseline = StableFlagBaseline()
    scores = baseline.predict_proba(X)
    
    expected = np.array([1.0, 0.0, 1.0])
    np.testing.assert_allclose(scores, expected)
    # Unstable relays have strictly higher predicted departure risk than stable relays
    assert scores[0] > scores[1]
    assert scores[2] > scores[1]


def test_session_length_baseline_monotonicity_and_tuning():
    # Continuous mode: p_hat = 1 / (1 + session_length)
    X = pd.DataFrame({"session_length": [1.0, 5.0, 24.0, 168.0]})
    baseline = SessionLengthBaseline(use_continuous_score=True)
    scores = baseline.predict_proba(X)
    
    # Strictly monotonically decreasing in session length (shorter session = higher risk)
    assert scores[0] > scores[1] > scores[2] > scores[3]
    assert np.isclose(scores[0], 0.5)  # 1 / (1 + 1) = 0.5
    assert np.isclose(scores[1], 1.0 / 6.0)

    # Threshold mode: tuning tau on training set
    X_train = pd.DataFrame({"session_length": [2.0, 4.0, 50.0, 100.0]})
    # Ground truth: short sessions (<10) departed (1.0), long sessions stayed (0.0)
    y_train = np.array([1.0, 1.0, 0.0, 0.0])
    
    thresh_baseline = SessionLengthBaseline(use_continuous_score=False)
    thresh_baseline.fit(X_train, y_train)
    
    # Evaluated on test
    X_test = pd.DataFrame({"session_length": [3.0, 200.0]})
    test_scores = thresh_baseline.predict_proba(X_test)
    assert test_scores[0] == 1.0  # short session departed
    assert test_scores[1] == 0.0  # long session stayed


def test_uptime_7d_baseline_bounds_and_scoring():
    X = pd.DataFrame({"availability_7d": [1.0, 0.8, 0.5, 0.0]})
    baseline = Uptime7dBaseline(use_continuous_score=True)
    scores = baseline.predict_proba(X)
    
    # p_hat = 1 - availability
    expected = np.array([0.0, 0.2, 0.5, 1.0])
    np.testing.assert_allclose(scores, expected)
    assert (scores >= 0.0).all() and (scores <= 1.0).all()


def test_baselines_missing_feature_raises_keyerror():
    X_invalid = pd.DataFrame({"unrelated_column": [1, 2, 3]})
    with pytest.raises(KeyError):
        StableFlagBaseline().predict_proba(X_invalid)
    with pytest.raises(KeyError):
        SessionLengthBaseline().predict_proba(X_invalid)
    with pytest.raises(KeyError):
        Uptime7dBaseline().predict_proba(X_invalid)
