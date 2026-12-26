"""Chronological train/gap/test dataset splitting with strict temporal leakage prevention."""

from typing import Tuple, Dict, Any, Optional
from dataclasses import dataclass, asdict
import pandas as pd
import numpy as np


@dataclass
class SplitMetadata:
    horizon: int
    train_fraction: float
    t_train_start: str
    t_train_end: str
    gap_hours: int
    t_gap_start: str
    t_gap_end: str
    t_test_start: str
    t_test_end: str
    n_train_timestamps: int
    n_gap_timestamps: int
    n_test_timestamps: int
    n_censored_timestamps: int
    n_train_samples: int
    n_gap_samples: int
    n_test_samples: int
    n_censored_samples: int
    train_pos_labels: int
    train_neg_labels: int
    train_prevalence: float
    test_pos_labels: int
    test_neg_labels: int
    test_prevalence: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def chronological_train_test_split(
    df: pd.DataFrame,
    horizon: int,
    train_fraction: float = 0.6,
) -> Tuple[pd.DataFrame, pd.DataFrame, SplitMetadata]:
    """
    Performs a strict chronological train/test split by unique consensus snapshot timestamps.
    
    CRITICAL RESEARCH METHODOLOGY:
    1. Splits chronologically by unique consensus timestamps, NEVER randomly by relay rows.
    2. Enforces a temporal GAP of exactly H hours immediately following the training cutoff:
       gap = (t_train_end, t_train_end + H hours].
       This ensures that no training label lookahead window overlaps into the test period.
    3. Test period begins strictly after t_train_end + H hours.
    4. Censored rows (where t + H > t_max) are excluded from supervised evaluation.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing 'consensus_hour' and the label column f'label_{horizon}h'.
    horizon : int
        Forecasting horizon in hours (e.g., 6 or 24).
    train_fraction : float
        Fraction of eligible timestamps allocated to training (default 0.6).
        
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, SplitMetadata]
        (train_df, test_df, split_metadata)
    """
    label_col = f"label_{horizon}h"
    censored_col = f"censored_{horizon}h"
    
    if label_col not in df.columns:
        raise ValueError(f"Label column {label_col} not found in DataFrame.")

    # Work with row masks: copying the whole table several times needs far more memory than the data.
    work_df = df
    hours = pd.to_datetime(work_df["consensus_hour"])

    # Separate censored rows at the boundary of the dataset
    if censored_col in work_df.columns:
        is_censored = work_df[censored_col].astype(bool) | work_df[label_col].isna()
    else:
        is_censored = work_df[label_col].isna()

    eligible = ~is_censored

    if not eligible.any():
        raise ValueError("No eligible (non-censored) observations available to split.")

    # Distinct timestamps in eligible data sorted
    eligible_timestamps = sorted(hours[eligible].unique())
    n_eligible_ts = len(eligible_timestamps)

    if n_eligible_ts < 2:
        raise ValueError(f"Only {n_eligible_ts} unique eligible timestamp(s) available; cannot split.")

    # 1. Training timestamps: first train_fraction of eligible timestamps
    n_train_ts = max(1, int(n_eligible_ts * train_fraction))
    train_timestamps = set(eligible_timestamps[:n_train_ts])
    
    t_train_start = eligible_timestamps[0]
    t_train_end = eligible_timestamps[n_train_ts - 1]

    # 2. Horizon Gap: (t_train_end, t_train_end + H hours]
    t_gap_start = t_train_end
    t_gap_end = t_train_end + pd.to_timedelta(horizon, unit="h")
    
    # Gap timestamps within eligible set
    gap_timestamps = {
        ts for ts in eligible_timestamps
        if t_gap_start < ts <= t_gap_end
    }

    # 3. Test timestamps: strictly after gap
    test_timestamps = {
        ts for ts in eligible_timestamps
        if ts > t_gap_end
    }

    if not test_timestamps:
        raise ValueError(
            f"Test set is empty after allocating training and {horizon}h gap. "
            "Increase dataset length or adjust train_fraction."
        )

    t_test_start = min(test_timestamps)
    t_test_end = max(test_timestamps)

    # Filter DataFrames
    train_df = work_df[eligible & (hours <= t_train_end)].copy()
    n_gap_samples = int((eligible & (hours > t_gap_start) & (hours <= t_gap_end)).sum())
    test_df = work_df[eligible & (hours > t_gap_end)].copy()
    for part in (train_df, test_df):
        part["consensus_hour"] = pd.to_datetime(part["consensus_hour"])

    # Calculate class balances
    y_train = train_df[label_col].values
    train_pos = int(np.sum(y_train == 1.0))
    train_neg = int(np.sum(y_train == 0.0))
    train_prev = float(train_pos / len(y_train)) if len(y_train) > 0 else 0.0

    y_test = test_df[label_col].values
    test_pos = int(np.sum(y_test == 1.0))
    test_neg = int(np.sum(y_test == 0.0))
    test_prev = float(test_pos / len(y_test)) if len(y_test) > 0 else 0.0

    censored_timestamps_count = int(hours[is_censored].nunique())

    metadata = SplitMetadata(
        horizon=horizon,
        train_fraction=train_fraction,
        t_train_start=t_train_start.strftime("%Y-%m-%d %H:%M:%S"),
        t_train_end=t_train_end.strftime("%Y-%m-%d %H:%M:%S"),
        gap_hours=horizon,
        t_gap_start=t_gap_start.strftime("%Y-%m-%d %H:%M:%S"),
        t_gap_end=t_gap_end.strftime("%Y-%m-%d %H:%M:%S"),
        t_test_start=t_test_start.strftime("%Y-%m-%d %H:%M:%S"),
        t_test_end=t_test_end.strftime("%Y-%m-%d %H:%M:%S"),
        n_train_timestamps=len(train_timestamps),
        n_gap_timestamps=len(gap_timestamps),
        n_test_timestamps=len(test_timestamps),
        n_censored_timestamps=censored_timestamps_count,
        n_train_samples=len(train_df),
        n_gap_samples=n_gap_samples,
        n_test_samples=len(test_df),
        n_censored_samples=int(is_censored.sum()),
        train_pos_labels=train_pos,
        train_neg_labels=train_neg,
        train_prevalence=round(train_prev, 4),
        test_pos_labels=test_pos,
        test_neg_labels=test_neg,
        test_prevalence=round(test_prev, 4),
    )

    return train_df, test_df, metadata
