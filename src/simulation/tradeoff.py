"""End-to-end circuit reliability vs. anonymity trade-off simulation engine."""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from src.simulation.policies import compute_policy_weights, SUPPORTED_POLICIES
from src.simulation.circuit import calculate_circuit_failure
from src.simulation.entropy import compute_distribution_entropy, compute_entropy_loss
from src.utils.constants import ALPHA_VALUES

logger = logging.getLogger(__name__)

SIMULATION_ASSUMPTIONS = [
    "3-hop circuit architecture (Guard -> Middle -> Exit).",
    "Each hop position is drawn independently with replacement from published relays in snapshot t.",
    "Guard is redrawn each simulated hour (non-persistent guard model).",
    "Consensus bandwidth is used directly for all positions without position weight multipliers.",
    "Relay family and /16 subnet co-location constraints are omitted (abstract model).",
    "Circuit failure occurs if any selected relay departs from at least one published consensus in (t, t + H].",
]


def run_circuit_simulation_for_horizon(
    test_df: pd.DataFrame,
    horizon: int,
    p_hat: np.ndarray,
    alpha_values: Sequence[float] = ALPHA_VALUES,
    random_seed: int = 42,
    dataset_identity: str = "synthetic",
    results_dir: Optional[Path] = Path("results"),
    save_artifacts: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Simulates circuit construction across all test consensus snapshots for a prediction horizon H.

    Evaluates:
    - Bandwidth-proportional selection (default baseline)
    - Stable-only selection
    - 7-day-uptime selection
    - Risk-weighted selection across all alpha values
    - Risk + Stable selection across all alpha values

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]
        - summary_df: Consolidated trade-off metrics table
        - hourly_df: Detailed snapshot-by-snapshot simulation records
        - metadata: Complete reproducibility and assumption metadata
    """
    logger.info(f"Running circuit trade-off simulation for H={horizon}h ({dataset_identity})...")

    work_df = test_df.copy()
    work_df["consensus_hour"] = pd.to_datetime(work_df["consensus_hour"])
    work_df["p_hat"] = np.asarray(p_hat, dtype=np.float64)

    label_col = f"label_{horizon}h"
    if label_col not in work_df.columns:
        raise KeyError(f"Label column '{label_col}' missing from test DataFrame.")

    unique_hours = sorted(work_df["consensus_hour"].unique())
    n_hours = len(unique_hours)
    logger.info(f"Evaluating {n_hours} unique test consensus snapshots...")

    # Group records by consensus hour for vectorised hourly evaluation
    hour_groups = work_df.groupby("consensus_hour")

    # Policy execution specifications: (policy_name, alpha)
    policy_specs = []
    # Baselines (alpha = 0)
    policy_specs.append(("bandwidth", 0.0))
    policy_specs.append(("stable_only", 0.0))
    policy_specs.append(("uptime_7d", 0.0))

    # Parametric risk policies across all alpha
    for a in alpha_values:
        policy_specs.append(("risk_weighted", float(a)))
        policy_specs.append(("risk_stable", float(a)))

    hourly_records = []

    for hour, group in hour_groups:
        bw = group["bw"].values.astype(np.float64)
        p_pred = group["p_hat"].values.astype(np.float64)
        flags = group[["flag_stable"]].copy() if "flag_stable" in group.columns else {"flag_stable": np.zeros(len(group))}
        avail_7d = group["availability_7d"].values.astype(np.float64) if "availability_7d" in group.columns else None
        y_true = group[label_col].values.astype(np.float64)

        for policy_name, alpha in policy_specs:
            try:
                pi = compute_policy_weights(
                    bw=bw,
                    p_hat=p_pred,
                    flags=flags,
                    availability_7d=avail_7d,
                    policy=policy_name,
                    alpha=alpha,
                )
                fail_res = calculate_circuit_failure(pi, y_true, hops=3)
                ent_res = compute_distribution_entropy(pi)

                hourly_records.append({
                    "consensus_hour": hour,
                    "horizon": horizon,
                    "policy": policy_name,
                    "alpha": alpha,
                    "single_position_failure": fail_res["single_position_failure"],
                    "circuit_failure_rate": fail_res["circuit_failure_rate"],
                    "entropy": ent_res["entropy"],
                    "effective_candidates": ent_res["effective_candidates"],
                    "candidate_pool_size": len(group),
                })
            except Exception as exc:
                logger.warning(f"Error computing {policy_name} (alpha={alpha}) at {hour}: {exc}")
                continue

    hourly_df = pd.DataFrame(hourly_records)

    # 2. Compute aggregate summary table
    summary_records = []
    
    # Baseline bandwidth metrics for comparative normalization
    bw_hourly = hourly_df[(hourly_df["policy"] == "bandwidth") & (hourly_df["alpha"] == 0.0)]
    mean_bw_failure = float(bw_hourly["circuit_failure_rate"].mean())
    mean_bw_entropy = float(bw_hourly["entropy"].mean())

    grouped_policy = hourly_df.groupby(["policy", "alpha"], sort=False)

    for (p_name, a_val), grp in grouped_policy:
        mean_fail = float(grp["circuit_failure_rate"].mean())
        std_fail = float(grp["circuit_failure_rate"].std())
        mean_ent = float(grp["entropy"].mean())
        std_ent = float(grp["entropy"].std())
        eff_cand = float(2.0 ** mean_ent)

        # Relative failure reduction vs bandwidth-only: (fail_bw - fail_pol) / fail_bw
        rel_reduction = (mean_bw_failure - mean_fail) / mean_bw_failure if mean_bw_failure > 0 else 0.0
        # Entropy loss: Delta H = H_bw - H_pol
        delta_h = mean_bw_entropy - mean_ent

        summary_records.append({
            "horizon": horizon,
            "policy": p_name,
            "alpha": a_val,
            "circuit_failure_rate": round(mean_fail, 6),
            "circuit_failure_std": round(std_fail, 6),
            "relative_reduction_pct": round(rel_reduction * 100.0, 2),
            "entropy_bits": round(mean_ent, 4),
            "entropy_loss_bits": round(delta_h, 4),
            "effective_candidates": round(eff_cand, 2),
            "num_hours_evaluated": len(grp),
            "dataset": dataset_identity,
        })

    summary_df = pd.DataFrame(summary_records)

    # Sort summary cleanly: baseline first, then policies
    summary_df.sort_values(
        by=["policy", "alpha"],
        key=lambda col: col.map(lambda v: (0 if v == "bandwidth" else (1 if v == "stable_only" else (2 if v == "uptime_7d" else 3)))) if col.name == "policy" else col,
        inplace=True
    )
    summary_df.reset_index(drop=True, inplace=True)

    metadata = {
        "dataset_identity": dataset_identity,
        "horizon": horizon,
        "random_seed": random_seed,
        "num_test_hours_evaluated": n_hours,
        "alpha_values": list(alpha_values),
        "supported_policies": SUPPORTED_POLICIES,
        "assumptions": SIMULATION_ASSUMPTIONS,
        "baseline_bandwidth_failure_rate": round(mean_bw_failure, 6),
        "baseline_bandwidth_entropy": round(mean_bw_entropy, 4),
        "execution_timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    }

    # 3. Persistence
    if save_artifacts and results_dir is not None:
        tables_dir = Path(results_dir) / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)

        summary_path = tables_dir / f"circuit_simulation_summary_{horizon}h.csv"
        summary_df.to_csv(summary_path, index=False)
        logger.info(f"Saved circuit summary table to {summary_path}")

        hourly_path = tables_dir / f"circuit_simulation_hourly_{horizon}h.csv"
        hourly_df.to_csv(hourly_path, index=False)
        logger.info(f"Saved hourly simulation records to {hourly_path}")

        meta_path = tables_dir / f"circuit_simulation_metadata_{horizon}h.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved simulation metadata to {meta_path}")

    return summary_df, hourly_df, metadata
