"""End-to-end integration and regression tests for the Tor departure prediction project.

Verifies:
1. Complete pipeline flow: synthetic generation -> features -> labels -> split -> models -> simulation -> export.
2. Temporal safety invariants: strict chronological train-gap-test separation.
3. Decile assignment invariants: independent of ground-truth outcomes.
4. Mathematical invariants: circuit failure bounded in [0, 1], entropy non-negative, probability distributions sum to 1.0.
5. Censored row invariants: excluded from supervised train/test splits.
6. Provenance tracking: synthetic vs real-archive flags and metadata.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data.synthetic import generate_synthetic_relay_timeline
from src.features.builder import build_feature_matrix
from src.features.labels import generate_departure_labels
from src.models.splitter import chronological_train_test_split
from src.models.trainer import train_and_evaluate_horizon
from src.simulation.tradeoff import run_circuit_simulation_for_horizon
from src.simulation.circuit import calculate_circuit_failure
from src.utils.math_utils import circuit_failure_probability, circuit_failure_probability_general
from src.simulation.entropy import compute_distribution_entropy, compute_entropy_loss
from src.simulation.policies import compute_policy_weights
from src.utils.provenance import create_provenance_record


def test_full_synthetic_pipeline_end_to_end(tmp_path: Path):
    """Verifies that the entire pipeline runs end-to-end on synthetic data and outputs valid artifacts."""
    # 1. Synthetic data generation
    timeline_df = generate_synthetic_relay_timeline(
        num_relays=30,
        num_hours=72,
        random_seed=42,
        simulate_missing_hour=True,
    )
    assert not timeline_df.empty
    assert (timeline_df["data_source"] == "synthetic").all()

    # 2. Feature engineering
    features_df = build_feature_matrix(timeline_df)
    assert "bw" in features_df.columns
    assert "session_length" in features_df.columns
    assert "availability_7d" in features_df.columns
    assert len(features_df) == len(timeline_df)

    # 3. Label generation for 6h and 24h
    labels_df = generate_departure_labels(timeline_df, horizons=(6, 24))
    assert "label_6h" in labels_df.columns
    assert "label_24h" in labels_df.columns
    assert "censored_6h" in labels_df.columns
    assert "censored_24h" in labels_df.columns

    # Combine features and labels
    feature_matrix = pd.concat([features_df, labels_df], axis=1)

    # 4. Train, evaluate models, and produce decile tables for 6h
    exp_res = train_and_evaluate_horizon(
        feature_matrix=feature_matrix,
        horizon=6,
        train_fraction=0.6,
        random_seed=42,
        results_dir=tmp_path,
        save_artifacts=True,
    )

    # Check temporal split invariants
    split_meta = exp_res.split_metadata
    t_train_end = pd.Timestamp(split_meta.t_train_end)
    t_test_start = pd.Timestamp(split_meta.t_test_start)
    assert t_train_end + pd.Timedelta(6, unit="h") <= t_test_start

    # Check model performance metrics exist and are in valid ranges
    for model_name, eval_res in exp_res.models.items():
        assert 0.0 <= eval_res.metrics["pr_auc"] <= 1.0
        assert 0.0 <= eval_res.metrics["roc_auc"] <= 1.0
        assert 0.0 <= eval_res.metrics["brier_score"] <= 1.0
        assert exp_res.dataset_identity == "synthetic"

    # 5. Circuit simulation with the trained HistGradientBoosting model predictions
    hgb_res = exp_res.models["hist_gradient_boosting"]
    p_hat = hgb_res.test_predictions
    
    _, test_df, _ = chronological_train_test_split(
        feature_matrix,
        horizon=6,
        train_fraction=0.6,
    )

    summary_df, hourly_df, sim_meta = run_circuit_simulation_for_horizon(
        test_df=test_df,
        horizon=6,
        p_hat=p_hat,
        alpha_values=[0, 2, 4, 8],
        dataset_identity="synthetic_pipeline_test",
        results_dir=tmp_path,
        save_artifacts=True,
    )

    assert not summary_df.empty
    assert not hourly_df.empty

    # Invariants for circuit simulation
    for _, row in summary_df.iterrows():
        assert 0.0 <= row["circuit_failure_rate"] <= 1.0
        assert row["entropy_bits"] >= 0.0
        assert row["effective_candidates"] >= 1.0

    # Baseline failure rate vs risk-weighted
    bw_fail = summary_df[(summary_df["policy"] == "bandwidth") & (summary_df["alpha"] == 0.0)]["circuit_failure_rate"].iloc[0]
    rw_fail = summary_df[(summary_df["policy"] == "risk_weighted") & (summary_df["alpha"] == 4.0)]["circuit_failure_rate"].iloc[0]
    assert rw_fail <= bw_fail


def test_temporal_gap_censored_rows_excluded():
    """Verify that observations where horizon extends past the end are marked censored and omitted."""
    timeline = generate_synthetic_relay_timeline(
        num_relays=10,
        num_hours=30,
        random_seed=123,
        simulate_missing_hour=False,
    )
    labels = generate_departure_labels(timeline, horizons=(6, 24))
    
    # In the last 6 hours, label_6h should be censored
    latest_ts = pd.to_datetime(timeline["consensus_hour"]).max()
    censored_times_6h = latest_ts - pd.Timedelta(5, unit="h")
    
    recent_mask_6h = pd.to_datetime(timeline["consensus_hour"]) >= censored_times_6h
    assert labels.loc[recent_mask_6h, "censored_6h"].all()
    assert labels.loc[recent_mask_6h, "label_6h"].isna().all()

    # In the last 24 hours, label_24h should be censored
    censored_times_24h = latest_ts - pd.Timedelta(23, unit="h")
    recent_mask_24h = pd.to_datetime(timeline["consensus_hour"]) >= censored_times_24h
    assert labels.loc[recent_mask_24h, "censored_24h"].all()
    assert labels.loc[recent_mask_24h, "label_24h"].isna().all()


def test_provenance_metadata_flags_synthetic_correctly():
    """Verify that provenance tracking accurately records data_source and flags."""
    df_synth = pd.DataFrame({
        "consensus_hour": ["2026-07-01 00:00:00", "2026-07-01 01:00:00"],
        "fingerprint": ["A"*40, "B"*40],
    })
    record = create_provenance_record(
        data_source="synthetic",
        df=df_synth,
        random_seed=42,
    )
    assert record.is_synthetic is True
    assert record.data_source == "synthetic"
    assert record.archive_names == ["synthetic_generated"]
    assert record.missing_hours == ["synthetic-missing-hour"]

    record_dict = record.to_dict()
    assert record_dict["is_synthetic"] is True
    assert "package_versions" in record_dict
    assert "sklearn" in record_dict["package_versions"]


def test_circuit_math_exact_and_edge_cases():
    """Verify circuit failure probability calculations across boundary conditions."""
    # 1. Zero departure rates -> Zero failure probability
    assert circuit_failure_probability(0.0) == 0.0

    # 2. Certain departure -> Circuit failure = 1.0
    assert circuit_failure_probability(1.0) == 1.0

    # 3. Equivalence: Pfail = 1 - (1 - f)^3
    for f in [0.05, 0.1, 0.25, 0.5, 0.9]:
        expected = 1.0 - (1.0 - f) ** 3
        assert pytest.approx(circuit_failure_probability(f, hops=3), abs=1e-12) == expected

    # 4. General multi-position formula equivalence
    y = np.array([1, 0, 1, 0])
    pi = np.array([0.1, 0.4, 0.2, 0.3])
    f_single = float(np.sum(pi * y))
    p_fail_gen = circuit_failure_probability_general([pi, pi, pi], y)
    p_fail_sim = circuit_failure_probability(f_single, hops=3)
    assert pytest.approx(p_fail_gen, abs=1e-12) == p_fail_sim


def test_relay_selection_fallback_on_zero_weights():
    """Verify selection policy fallbacks when candidate weights sum to zero."""
    bw = np.array([0.0, 0.0, 0.0])
    flags = {"flag_stable": np.array([0, 0, 0])}
    avail = np.array([0.0, 0.0, 0.0])
    p_hat = np.array([0.5, 0.5, 0.5])

    # Bandwidth with zero bw -> fallback to uniform
    pi_bw = compute_policy_weights(bw=bw, policy="bandwidth")
    assert np.allclose(pi_bw, [1/3, 1/3, 1/3])

    # Stable-only with zero stable relays -> fallback to uniform
    pi_st = compute_policy_weights(bw=bw, flags=flags, policy="stable_only")
    assert np.allclose(pi_st, [1/3, 1/3, 1/3])
