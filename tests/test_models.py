"""Deterministic unit tests for model training, baselines, evaluation, and leakage prevention."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.models.logistic import LogisticRegressionModel
from src.models.gradient_boosting import HistGradientBoostingModel
from src.models.evaluation import (
    compute_evaluation_metrics,
    compute_risk_deciles,
    check_decile_monotonicity,
)
from src.models.trainer import (
    train_and_evaluate_horizon,
    FEATURE_COLUMNS,
)
from src.data.synthetic import generate_synthetic_relay_timeline
from src.features.builder import build_feature_matrix
from src.features.labels import generate_departure_labels


def test_evaluation_metrics_standard():
    # Ground truth with both classes
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.35, 0.8])
    
    metrics = compute_evaluation_metrics(y_true, y_prob)
    
    assert "pr_auc" in metrics
    assert "roc_auc" in metrics
    assert "brier_score" in metrics
    assert "departure_prevalence" in metrics
    
    assert metrics["departure_prevalence"] == 0.5
    # Hand-calculated analytical values:
    # Average Precision: (0.5 * 1.0) + (0.5 * (2/3)) = 5/6 = 0.8333...
    assert np.isclose(metrics["pr_auc"], 5.0 / 6.0, atol=1e-4)
    # ROC-AUC: 3 wins out of 4 discordant pairs = 0.75
    assert np.isclose(metrics["roc_auc"], 0.75, atol=1e-4)
    # Brier: (0.01 + 0.16 + 0.4225 + 0.04) / 4 = 0.6325 / 4 = 0.158125
    assert np.isclose(metrics["brier_score"], 0.15813, atol=1e-4)


def test_decile_assignment_independent_of_ground_truth():
    # Ranks and decile groupings must be determined SOLELY by predicted risks
    rng = np.random.default_rng(42)
    n = 100
    y_prob = rng.uniform(0.0, 1.0, size=n)
    y_true_A = (rng.uniform(0.0, 1.0, size=n) < 0.5).astype(float)
    y_true_B = 1.0 - y_true_A  # Completely inverted outcomes!
    
    deciles_A = compute_risk_deciles(y_true_A, y_prob, n_bins=10)
    deciles_B = compute_risk_deciles(y_true_B, y_prob, n_bins=10)
    
    # Decile groups, sample counts, and predicted risk statistics must be 100% IDENTICAL
    np.testing.assert_array_equal(deciles_A["n_samples"], deciles_B["n_samples"])
    np.testing.assert_allclose(deciles_A["min_predicted_risk"], deciles_B["min_predicted_risk"])
    np.testing.assert_allclose(deciles_A["max_predicted_risk"], deciles_B["max_predicted_risk"])
    np.testing.assert_allclose(deciles_A["mean_predicted_risk"], deciles_B["mean_predicted_risk"])


def test_baseline_brier_vs_constant_predictor_properties():
    # Demonstrates mathematical principle:
    # A binary uncalibrated predictor (predicting 0 or 1) can have higher Brier loss
    # than predicting the base rate prevalence if the classes are noisy.
    y_true = np.array([0] * 40 + [1] * 60)  # prevalence = 0.60
    base_rate = y_true.mean()
    p_const = np.full_like(y_true, base_rate, dtype=float)
    brier_const = float(np.mean((y_true - p_const) ** 2))
    assert np.isclose(brier_const, base_rate * (1.0 - base_rate))  # 0.6 * 0.4 = 0.24

    # Binary heuristic predictor with 20% error rate:
    # Predicts 0 for 40 negatives (correct) and for 20 positives (false negatives)
    # Predicts 1 for 40 positives (correct)
    p_heuristic = np.array([0.0] * 60 + [1.0] * 40)
    brier_heuristic = float(np.mean((y_true - p_heuristic) ** 2))  # 20 errors of size 1^2 / 100 = 0.20
    assert np.isclose(brier_heuristic, 0.20)
    
    # If error rate rises to 30%, brier is 0.30, which is WORSE than constant base rate (0.24)!
    p_noisy_heuristic = np.array([0.0] * 70 + [1.0] * 30)  # 30 false negatives
    brier_noisy = float(np.mean((y_true - p_noisy_heuristic) ** 2))
    assert brier_noisy == 0.30
    assert brier_noisy > brier_const  # Proven: uncalibrated heuristic has worse Brier than base rate!


def test_evaluation_metrics_single_class_explicit_handling():
    # Edge case 1: all negative
    y_all_zero = np.zeros(20)
    y_prob = np.linspace(0.1, 0.9, 20)
    m_zero = compute_evaluation_metrics(y_all_zero, y_prob)
    assert np.isnan(m_zero["pr_auc"])
    assert np.isnan(m_zero["roc_auc"])
    assert m_zero["departure_prevalence"] == 0.0
    assert m_zero["brier_score"] > 0.0

    # Edge case 2: all positive
    y_all_one = np.ones(20)
    m_one = compute_evaluation_metrics(y_all_one, y_prob)
    assert np.isnan(m_one["pr_auc"])
    assert np.isnan(m_one["roc_auc"])
    assert m_one["departure_prevalence"] == 1.0

    # Edge case 3: empty or mismatched lengths raise ValueError
    with pytest.raises(ValueError):
        compute_evaluation_metrics(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        compute_evaluation_metrics(np.array([0, 1]), np.array([0.5]))
    with pytest.raises(ValueError):
        compute_evaluation_metrics(np.array([0, np.nan]), np.array([0.5, 0.5]))


def test_risk_deciles_construction_and_invariants():
    rng = np.random.default_rng(42)
    n = 200
    y_prob = rng.uniform(0.0, 1.0, size=n)
    y_true = (rng.uniform(0.0, 1.0, size=n) < y_prob).astype(float)
    
    deciles_df = compute_risk_deciles(y_true, y_prob, n_bins=10)
    
    assert len(deciles_df) == 10
    assert list(deciles_df["decile"]) == [f"D{i+1}" for i in range(10)]
    assert deciles_df["n_samples"].sum() == n
    
    # Invariant: min <= mean <= max
    for _, row in deciles_df.iterrows():
        assert row["min_predicted_risk"] <= row["mean_predicted_risk"] <= row["max_predicted_risk"]
        assert 0.0 <= row["observed_prevalence"] <= 1.0
        assert row["observed_departures"] <= row["n_samples"]


def test_risk_deciles_tied_scores_discrete_baselines():
    # Simulates StableFlag output: only 0.0 and 1.0 scores
    n = 100
    y_prob = np.array([0.0] * 60 + [1.0] * 40)
    y_true = np.array([0.0] * 50 + [1.0] * 10 + [0.0] * 10 + [1.0] * 30)
    
    # Should not raise "Bin edges must be unique" error
    deciles_df = compute_risk_deciles(y_true, y_prob, n_bins=10)
    
    assert len(deciles_df) == 10
    assert deciles_df["n_samples"].sum() == n
    assert (deciles_df["n_samples"] == 10).all()


def test_risk_deciles_small_sample_transparent():
    # Fewer samples than 10 bins
    y_true = np.array([0.0, 1.0, 0.0, 1.0])
    y_prob = np.array([0.1, 0.8, 0.2, 0.9])
    
    deciles_df = compute_risk_deciles(y_true, y_prob, n_bins=10)
    
    # Should gracefully create min(n_bins, n_samples) = 4 bins
    assert len(deciles_df) == 4
    assert list(deciles_df["decile"]) == ["D1", "D2", "D3", "D4"]
    assert deciles_df["n_samples"].sum() == 4


def test_decile_monotonicity_check():
    # Perfect monotonic
    mono_df = pd.DataFrame({
        "decile": [f"D{i+1}" for i in range(10)],
        "observed_prevalence": [0.02, 0.05, 0.10, 0.12, 0.18, 0.25, 0.35, 0.45, 0.60, 0.80],
    })
    check_mono = check_decile_monotonicity(mono_df)
    assert check_mono["is_monotonic_increasing"] is True
    assert check_mono["spearman_correlation"] == 1.0
    assert check_mono["d10_d1_prevalence_ratio"] == 40.0  # 0.80 / 0.02
    assert check_mono["prevalence_spread"] == 0.78

    # Non-monotonic
    non_mono_df = pd.DataFrame({
        "decile": [f"D{i+1}" for i in range(10)],
        "observed_prevalence": [0.5, 0.1, 0.2, 0.3, 0.4, 0.1, 0.6, 0.2, 0.8, 0.3],
    })
    check_non = check_decile_monotonicity(non_mono_df)
    assert check_non["is_monotonic_increasing"] is False
    assert check_non["spearman_correlation"] < 0.8


def test_train_only_preprocessing_leakage_prevention():
    # Construct train dataset with numeric feature mean = 10.0
    X_train = pd.DataFrame({
        "session_length": [10.0, 10.0, 10.0, 10.0],
        "bw": [100.0, 100.0, 100.0, 100.0],
        "flag_stable": [1, 0, 1, 0],
    })
    y_train = np.array([0, 1, 0, 1])

    model = LogisticRegressionModel(random_seed=42)
    model.fit(X_train, y_train)

    # Inspect fitted StandardScaler in pipeline
    preprocessor = model.pipeline.named_steps["preprocessor"]
    scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    
    # Train mean of session_length is 10.0, bw is 100.0
    np.testing.assert_allclose(scaler.mean_, np.array([10.0, 100.0]))

    # Now evaluate on test data with radically different distribution (mean = 10000.0)
    X_test = pd.DataFrame({
        "session_length": [10000.0, 10000.0],
        "bw": [50000.0, 50000.0],
        "flag_stable": [1, 0],
    })
    probs = model.predict_proba(X_test)
    assert len(probs) == 2
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    # The scaler mean_ must still strictly reflect training mean (no leak!)
    np.testing.assert_allclose(scaler.mean_, np.array([10.0, 100.0]))


def test_hist_gradient_boosting_handles_nans():
    # Pass data containing NaNs in numeric columns (like bw_delta_24h)
    X_train = pd.DataFrame({
        "session_length": [1.0, 5.0, 24.0, 100.0, 2.0, 3.0],
        "bw_delta_24h": [np.nan, 20.0, -10.0, np.nan, 5.0, -15.0],
        "flag_stable": [0, 1, 1, 1, 0, 0],
    })
    y_train = np.array([1, 0, 0, 0, 1, 1])

    hgb = HistGradientBoostingModel(random_seed=42)
    hgb.fit(X_train, y_train)

    X_test = pd.DataFrame({
        "session_length": [10.0, 1.0],
        "bw_delta_24h": [np.nan, 50.0],
        "flag_stable": [1, 0],
    })
    probs = hgb.predict_proba(X_test)
    assert len(probs) == 2
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    # Unstable short session should have higher departure risk
    assert probs[1] > probs[0]


def test_end_to_end_train_and_evaluate_synthetic_horizons(tmp_path: Path):
    # Synthetic timeline with enough hours for train, 24h gap, and test
    df_timeline = generate_synthetic_relay_timeline(
        num_relays=30,
        num_hours=120,
        random_seed=42,
        simulate_missing_hour=True,
    )
    
    # Build features
    features_df = build_feature_matrix(df_timeline)
    
    # Build departure labels for 6h and 24h
    labels_df = generate_departure_labels(df_timeline, horizons=(6, 24))
    
    # Combine into full feature matrix
    combined_matrix = pd.concat([features_df, labels_df], axis=1)

    for horizon in (6, 24):
        exp_res = train_and_evaluate_horizon(
            feature_matrix=combined_matrix,
            horizon=horizon,
            train_fraction=0.6,
            random_seed=42,
            results_dir=tmp_path,
            save_artifacts=True,
        )

        # 1. Check models evaluated
        expected_models = [
            "hist_gradient_boosting",
            "logistic_regression",
            "stable_flag_baseline",
            "session_length_baseline",
            "uptime_7d_baseline",
        ]
        assert set(exp_res.models.keys()) == set(expected_models)

        # 2. Check strict chronological gap
        t_train_end = pd.Timestamp(exp_res.split_metadata.t_train_end)
        t_test_start = pd.Timestamp(exp_res.split_metadata.t_test_start)
        assert t_train_end + pd.Timedelta(horizon, unit="h") <= t_test_start

        # 3. Check summary table
        summary_table = exp_res.to_summary_table()
        assert len(summary_table) == 5
        assert "pr_auc" in summary_table.columns
        assert "roc_auc" in summary_table.columns
        assert "brier_score" in summary_table.columns
        assert "dataset" in summary_table.columns
        assert (summary_table["dataset"] == "synthetic").all()

        # 4. Check saved artifacts exist
        tables_dir = tmp_path / "tables"
        models_dir = tmp_path / "models"
        assert (tables_dir / f"metrics_summary_{horizon}h.csv").exists()
        assert (tables_dir / f"split_metadata_{horizon}h.json").exists()
        assert (tables_dir / f"experiment_metadata_{horizon}h.json").exists()

        for m_name in expected_models:
            assert (tables_dir / f"deciles_{m_name}_{horizon}h.csv").exists()
            assert (models_dir / f"{m_name}_{horizon}h.joblib").exists()
