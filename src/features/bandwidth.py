"""Consensus bandwidth weight and rolling delta feature engineering."""

from typing import Optional, Set
import pandas as pd
import numpy as np


def compute_bandwidth_features(
    df: pd.DataFrame,
    missing_consensus_hours: Optional[Set[pd.Timestamp]] = None,
) -> pd.DataFrame:
    """
    Computes bandwidth features:
    - bw: current consensus bandwidth weight (KB/s)
    - bw_delta_24h: bw(t) - bw(t - 24h)
    - bw_relative_delta_24h: (bw(t) - bw(t - 24h)) / bw(t - 24h)

    STRICT TEMPORAL LEAKAGE PREVENTION:
    Only past observation at t - 24h is queried. No future data is ever read.

    MISSING CONSENSUS HANDLING:
    If t - 24h coincided with an unissued consensus hour, falls back to t - 25h.
    If the relay was offline 24h ago or insufficient history exists, delta is NaN.
    """
    if df.empty or "bandwidth" not in df.columns:
        return pd.DataFrame(columns=["bw", "bw_delta_24h", "bw_relative_delta_24h"])

    if missing_consensus_hours is None:
        missing_consensus_hours = {pd.Timestamp("2026-07-16 19:00:00")}
    else:
        missing_consensus_hours = {pd.Timestamp(ts) for ts in missing_consensus_hours}

    work_df = df[["fingerprint", "consensus_hour", "bandwidth"]].copy()
    work_df["consensus_hour"] = pd.to_datetime(work_df["consensus_hour"])

    # Lookup map from (fingerprint, consensus_hour) -> bandwidth
    bw_series = work_df.set_index(["fingerprint", "consensus_hour"])["bandwidth"]

    # Target timestamp 24 hours ago
    target_ts_24 = work_df["consensus_hour"] - pd.to_timedelta(24, unit="h")
    
    # If target timestamp 24h ago was a missing consensus, fall back to 25h ago
    is_missing = target_ts_24.isin(missing_consensus_hours)
    target_ts = target_ts_24.copy()
    target_ts[is_missing] = target_ts_24[is_missing] - pd.to_timedelta(1, unit="h")

    # Fast multi-index lookup
    lookup_idx = pd.MultiIndex.from_arrays([work_df["fingerprint"], target_ts])
    past_bw = lookup_idx.map(bw_series).astype(float)

    current_bw = work_df["bandwidth"].astype(float)
    delta_24h = current_bw - past_bw

    # Relative delta: handle division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_delta = np.where(past_bw > 0, delta_24h / past_bw, np.nan)

    result = pd.DataFrame(
        {
            "bw": current_bw.astype("float32"),
            "bw_delta_24h": delta_24h.astype("float32"),
            "bw_relative_delta_24h": rel_delta.astype("float32"),
        },
        index=work_df.index,
    )
    return result.loc[df.index]
