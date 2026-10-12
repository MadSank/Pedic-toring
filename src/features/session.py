"""Session length, first-seen age, and restart count tracking for Tor relays."""

from typing import Set, Optional
import pandas as pd
import numpy as np


def compute_session_features(
    df: pd.DataFrame,
    missing_consensus_hours: Optional[Set[pd.Timestamp]] = None,
) -> pd.DataFrame:
    """
    Computes historical session features for each (relay, consensus_hour) record:
    - session_length: continuous consecutive consensus appearances ending at t (hours).
    - time_since_first_seen: hours elapsed since relay was first observed up to t.
    - restart_count: cumulative number of session resets (reappearances after absence).

    STRICT TEMPORAL SAFETY:
    All calculations at row t use strictly past and current observations (<= t).
    No future data is ever inspected.

    MISSING CONSENSUS HANDLING:
    If a 2-hour gap between consecutive observations is caused entirely by an
    unissued/missing directory authority consensus (e.g., 2026-07-16 19:00:00),
    the session is treated as continuous and does NOT reset.
    """
    if df.empty:
        return pd.DataFrame(columns=["session_length", "time_since_first_seen", "restart_count"])

    if missing_consensus_hours is None:
        missing_consensus_hours = {pd.Timestamp("2026-07-16 19:00:00")}
    else:
        missing_consensus_hours = {pd.Timestamp(ts) for ts in missing_consensus_hours}

    # Ensure sorted by fingerprint and consensus_hour
    work_df = df[["fingerprint", "consensus_hour"]].copy()
    work_df["consensus_hour"] = pd.to_datetime(work_df["consensus_hour"])
    work_df.sort_values(by=["fingerprint", "consensus_hour"], inplace=True)

    # Compute difference from previous observation of the same relay in hours
    prev_hour = work_df.groupby("fingerprint")["consensus_hour"].shift(1)
    diff_hours = (work_df["consensus_hour"] - prev_hour).dt.total_seconds() / 3600.0

    # First observation of a relay has NaN prev_hour
    is_first_obs = prev_hour.isna()

    # Determine if a gap represents a genuine departure or a missing consensus
    # Gap == 1 is strictly consecutive
    # Gap == 2 with the intermediate hour in missing_consensus_hours is continuous
    intermediate_hour = prev_hour + pd.to_timedelta(1, unit="h")
    is_missing_consensus_gap = (diff_hours == 2.0) & intermediate_hour.isin(missing_consensus_hours)
    
    is_continuous = (diff_hours == 1.0) | is_missing_consensus_gap
    # A new session boundary starts if it's the first observation OR if it was not continuous
    is_new_session = is_first_obs | (~is_continuous)

    # Session group ID per relay
    session_id = is_new_session.astype(int).groupby(work_df["fingerprint"]).cumsum()

    # Session length: cumulative count of consecutive consensus hours within the same session
    session_length = work_df.groupby(["fingerprint", session_id]).cumcount() + 1

    # Restart count: number of restarts prior to current session (first session has 0 restarts)
    restart_count = session_id - 1

    # Time since first seen: current hour minus first observed hour for this relay
    first_seen = work_df.groupby("fingerprint")["consensus_hour"].transform("min")
    time_since_first_seen = (work_df["consensus_hour"] - first_seen).dt.total_seconds() / 3600.0

    result = pd.DataFrame(
        {
            "session_length": session_length.astype("int32"),
            "time_since_first_seen": time_since_first_seen.astype("float32"),
            "restart_count": restart_count.astype("int32"),
        },
        index=work_df.index,
    )
    
    # Return in original index order
    return result.loc[df.index]
