"""Rolling 7-day availability calculation for Tor relays."""

import pandas as pd
import numpy as np


def compute_availability_features(
    df: pd.DataFrame,
    window_hours: int = 168,
) -> pd.DataFrame:
    """
    Computes 7-day (168-hour) rolling availability for each relay observation:
    
        availability_7d = (# appearances of relay in (t - 168h, t]) /
                          (# published network consensuses in (t - 168h, t])

    STRICT TEMPORAL LEAKAGE PREVENTION:
    Only consensuses published at or before t are included in the rolling window.
    No future data is ever accessed.

    MISSING CONSENSUS RESILIENCE:
    The denominator reflects the actual number of consensuses published by Tor directory
    authorities within the rolling window (e.g. 167 if one was missing), ensuring
    administrative gaps are not penalized as relay downtime.
    """
    if df.empty:
        return pd.DataFrame(columns=["availability_7d"])

    work_df = df[["fingerprint", "consensus_hour"]].copy()
    work_df["consensus_hour"] = pd.to_datetime(work_df["consensus_hour"])
    work_df["present"] = 1.0

    # 1. Compute denominator: count of published consensuses in (t - window_hours, t]
    unique_hours = pd.Series(work_df["consensus_hour"].unique()).sort_values().reset_index(drop=True)
    published_df = pd.DataFrame({"consensus_hour": unique_hours, "published": 1.0})
    published_df.sort_values(by="consensus_hour", inplace=True)
    
    rolling_denom = published_df.rolling(f"{window_hours}h", on="consensus_hour")["published"].sum()
    denom_map = dict(zip(published_df["consensus_hour"], rolling_denom))

    # 2. Compute numerator: count of appearances for each relay in (t - window_hours, t]
    work_df.sort_values(by=["fingerprint", "consensus_hour"], inplace=True)
    rolling_num = work_df.groupby("fingerprint").rolling(f"{window_hours}h", on="consensus_hour")["present"].sum()

    # Align by values since both are sorted identically by [fingerprint, consensus_hour]
    work_df["num"] = rolling_num.values
    work_df["denom"] = work_df["consensus_hour"].map(denom_map).astype(float)
    
    # Calculate availability
    work_df["availability_7d"] = (
        (work_df["num"] / work_df["denom"]).clip(0.0, 1.0).astype("float32")
    )

    result = pd.DataFrame({"availability_7d": work_df["availability_7d"]}, index=work_df.index)
    return result.loc[df.index]
