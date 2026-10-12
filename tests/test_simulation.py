"""Deterministic unit tests for circuit reliability and trade-off simulation."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.simulation.circuit import calculate_circuit_failure, simulate_circuit_sampling
from src.simulation.tradeoff import run_circuit_simulation_for_horizon


def test_analytical_circuit_failure_exact():
    # 2 relays: relay 0 departs (y=1), relay 1 stays (y=0)
    # pi = [0.2, 0.8] -> f = 0.2
    # P_fail = 1 - (1 - 0.2)^3 = 1 - 0.8^3 = 1 - 0.512 = 0.488
    pi = np.array([0.2, 0.8])
    y = np.array([1.0, 0.0])
    res = calculate_circuit_failure(pi, y, hops=3)
    assert np.isclose(res["single_position_failure"], 0.2)
    assert np.isclose(res["circuit_failure_rate"], 0.488)
    assert np.isclose(res["circuit_survival_rate"], 0.512)


def test_monte_carlo_sampling_confidence_interval():
    # Large sample (20,000 circuits) -> empirical rate must enclose analytical rate
    pi = np.array([0.2, 0.8])
    y = np.array([1.0, 0.0])
    mc_res = simulate_circuit_sampling(pi, y, num_circuits=20000, hops=3, random_seed=42)
    
    # Expected analytical rate is 0.488
    analytical_rate = 0.488
    assert mc_res["ci_95_low"] <= analytical_rate <= mc_res["ci_95_high"]
    assert np.isclose(mc_res["empirical_failure_rate"], analytical_rate, atol=0.015)


def test_end_to_end_circuit_tradeoff_simulation(tmp_path: Path):
    # Construct synthetic test dataframe across 3 hours
    base_time = pd.Timestamp("2026-07-05 00:00:00")
    records = []
    rng = np.random.default_rng(42)
    for h in range(3):
        ts = base_time + pd.Timedelta(h, unit="h")
        for i in range(20):
            records.append({
                "consensus_hour": ts,
                "fingerprint": f"RELAY{i:03d}" + "0"*32,
                "bw": float(rng.integers(100, 5000)),
                "flag_stable": int(rng.random() < 0.6),
                "availability_7d": float(rng.uniform(0.5, 1.0)),
                "label_6h": float(rng.random() < 0.3),
            })
    test_df = pd.DataFrame(records)
    # Synthetic predicted risks
    p_hat = rng.uniform(0.05, 0.60, size=len(test_df))

    summary_df, hourly_df, meta = run_circuit_simulation_for_horizon(
        test_df=test_df,
        horizon=6,
        p_hat=p_hat,
        alpha_values=[0, 4, 16],
        dataset_identity="synthetic_test",
        results_dir=tmp_path,
        save_artifacts=True,
    )

    # 1. Summary table validation
    assert not summary_df.empty
    assert "circuit_failure_rate" in summary_df.columns
    assert "relative_reduction_pct" in summary_df.columns
    assert "entropy_bits" in summary_df.columns
    assert "entropy_loss_bits" in summary_df.columns
    assert "effective_candidates" in summary_df.columns

    # 2. Baseline bandwidth failure rate reduction is 0.0%
    bw_row = summary_df[(summary_df["policy"] == "bandwidth") & (summary_df["alpha"] == 0.0)].iloc[0]
    assert np.isclose(bw_row["relative_reduction_pct"], 0.0)
    assert np.isclose(bw_row["entropy_loss_bits"], 0.0)

    # 3. Artifact files created
    tables_dir = tmp_path / "tables"
    assert (tables_dir / "circuit_simulation_summary_6h.csv").exists()
    assert (tables_dir / "circuit_simulation_hourly_6h.csv").exists()
    assert (tables_dir / "circuit_simulation_metadata_6h.json").exists()
