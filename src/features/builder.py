"""Orchestrates feature extraction into a unified, leak-free feature matrix."""

import logging
from pathlib import Path
from typing import Optional, Set
import pandas as pd

from src.features.session import compute_session_features
from src.features.availability import compute_availability_features
from src.features.bandwidth import compute_bandwidth_features
from src.features.flags import compute_flag_features

logger = logging.getLogger(__name__)


def build_feature_matrix(
    df: pd.DataFrame,
    missing_consensus_hours: Optional[Set[pd.Timestamp]] = None,
) -> pd.DataFrame:
    """
    Builds the complete feature matrix from a consensus timeline DataFrame.

    All engineered features strictly adhere to temporal causality:
    Every feature at consensus snapshot t uses strictly data published at or before t.
    No future consensus observations are accessed.
    
    Returns
    -------
    pd.DataFrame
        Matrix containing identifiers (fingerprint, nickname, consensus_hour, data_source)
        and all numeric/binary features:
        - session_length
        - time_since_first_seen
        - restart_count
        - availability_7d
        - bw
        - bw_delta_24h
        - bw_relative_delta_24h
        - flag_stable
        - flag_guard
        - flag_exit
        - flag_fast
        - flag_running
        - flag_valid
    """
    if df.empty:
        logger.warning("Input timeline is empty. Returning empty feature matrix.")
        return pd.DataFrame()

    logger.info(f"Building feature matrix for {len(df):,} records...")

    # 1. Base identifiers
    id_cols = ["fingerprint", "nickname", "consensus_hour"]
    if "data_source" in df.columns:
        id_cols.append("data_source")
        
    base_df = df[id_cols].copy()
    base_df["consensus_hour"] = pd.to_datetime(base_df["consensus_hour"])

    # 2. Compute feature groups
    logger.info("Computing session features (length, restarts, age)...")
    session_df = compute_session_features(df, missing_consensus_hours=missing_consensus_hours)

    logger.info("Computing 7-day rolling availability features...")
    avail_df = compute_availability_features(df, window_hours=168)

    logger.info("Computing bandwidth features (weight, 24h delta, relative delta)...")
    bw_df = compute_bandwidth_features(df, missing_consensus_hours=missing_consensus_hours)

    logger.info("Computing flag binary indicators...")
    flags_df = compute_flag_features(df)

    # 3. Concatenate all columns
    feature_matrix = pd.concat([base_df, session_df, avail_df, bw_df, flags_df], axis=1)
    
    logger.info(f"Feature matrix built successfully: shape {feature_matrix.shape}.")
    return feature_matrix


def save_feature_matrix(df: pd.DataFrame, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, engine="pyarrow", compression="snappy")
    logger.info(f"Saved feature matrix to {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB).")
    return out_path


def load_feature_matrix(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Feature matrix file not found: {path}")
    return pd.read_parquet(path, engine="pyarrow")
