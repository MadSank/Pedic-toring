"""Departure label generator for Tor relays over forecasting horizons H in {6, 24}."""

import logging
from typing import Sequence, Optional, Set, Dict, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def generate_departure_labels(
    df: pd.DataFrame,
    horizons: Sequence[int] = (6, 24),
    missing_consensus_hours: Optional[Set[pd.Timestamp]] = None,
) -> pd.DataFrame:
    """
    Generates binary departure labels y(i, t, H) for forecasting horizons H in hours:
    
        y_i(t, H) = 1  if relay i is absent from at least one published consensus in (t, t + H]
        y_i(t, H) = 0  if relay i is present in ALL published consensuses in (t, t + H]
        y_i(t, H) = NaN (censored) if (t, t + H] extends beyond the available dataset

    RESEARCH CORRECTNESS RULES:
    1. Unissued / missing directory authority consensuses (e.g., 2026-07-16 19:00:00 UTC)
       do NOT count as relay departures. A departure only occurs if a published consensus
       lacks the relay.
    2. Incomplete horizon at the dataset boundary (t + H > t_max) is strictly marked as
       censored (NaN); it is NEVER defaulted to 0.
    
    Parameters
    ----------
    df : pd.DataFrame
        Consensus observations containing 'fingerprint' and 'consensus_hour'.
    horizons : Sequence[int]
        Forecasting horizons in hours, default (6, 24).
    missing_consensus_hours : Optional[Set[pd.Timestamp]]
        Known unissued consensus timestamps.
        
    Returns
    -------
    pd.DataFrame
        DataFrame indexed like df with columns for each horizon H:
        - label_{H}h: float (0.0, 1.0, or np.nan if censored)
        - censored_{H}h: bool (True if horizon extends past dataset end)
    """
    if df.empty or "consensus_hour" not in df.columns or "fingerprint" not in df.columns:
        cols = []
        for h in horizons:
            cols.extend([f"label_{h}h", f"censored_{h}h"])
        return pd.DataFrame(columns=cols)

    work_df = df[["fingerprint", "consensus_hour"]].copy()
    work_df["consensus_hour"] = pd.to_datetime(work_df["consensus_hour"])

    # All unique published consensus hours sorted as DatetimeIndex
    all_published_dt = pd.DatetimeIndex(sorted(work_df["consensus_hour"].unique()))
    if len(all_published_dt) == 0:
        return pd.DataFrame()
        
    t_max = all_published_dt[-1]
    all_pub_i8 = all_published_dt.asi8

    results: Dict[str, pd.Series] = {}

    for H in horizons:
        h_delta = pd.Timedelta(H, unit="h")
        target_pub_i8 = (all_published_dt + h_delta).asi8
        
        # 1. Precompute number of published consensuses in (t, t + H] for every snapshot t
        # In all_pub_i8, count how many elements fall in (t, t + H]
        idx_right = np.searchsorted(all_pub_i8, target_pub_i8, side="right")
        idx_left = np.searchsorted(all_pub_i8, all_pub_i8, side="right")
        pub_counts = idx_right - idx_left
        pub_count_map = dict(zip(all_published_dt, pub_counts))

        # Check boundary censoring: t + H > t_max
        is_censored = work_df["consensus_hour"] + h_delta > t_max

        # 2. For each relay, calculate appearances in (t, t + H]
        work_sorted = work_df.sort_values(by=["fingerprint", "consensus_hour"])
        
        relay_obs_counts = np.zeros(len(work_sorted), dtype=np.int32)
        
        # Group indices by fingerprint
        grouped = work_sorted.groupby("fingerprint", sort=False)
        for _, group_indices in grouped.indices.items():
            # Get timestamps for this relay
            relay_times_dt = pd.DatetimeIndex(work_sorted["consensus_hour"].iloc[group_indices])
            relay_times_i8 = relay_times_dt.asi8
            relay_targets_i8 = (relay_times_dt + h_delta).asi8
            n_obs = len(relay_times_i8)
            
            # Find index in relay_times where time <= t + H
            r_right = np.searchsorted(relay_times_i8, relay_targets_i8, side="right")
            k_indices = np.arange(n_obs, dtype=np.int32)
            relay_counts_in_window = r_right - (k_indices + 1)
            
            relay_obs_counts[group_indices] = relay_counts_in_window

        # Map published counts in window
        expected_pub = work_sorted["consensus_hour"].map(pub_count_map).values

        # Label is 0 if appearances in window == published count in window, else 1
        labels = np.where(relay_obs_counts == expected_pub, 0.0, 1.0)
        
        # Apply censoring: censored rows become NaN
        censored_mask = is_censored.loc[work_sorted.index].values
        labels[censored_mask] = np.nan

        # Store in results aligned with work_df index
        label_series = pd.Series(labels, index=work_sorted.index).loc[df.index]
        censored_series = pd.Series(censored_mask, index=work_sorted.index).loc[df.index]

        results[f"label_{H}h"] = label_series.astype("float32")
        results[f"censored_{H}h"] = censored_series.astype(bool)

    return pd.DataFrame(results, index=df.index)
