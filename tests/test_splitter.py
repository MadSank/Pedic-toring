"""Unit tests for chronological dataset splitting, horizon gap enforcement, and leakage prevention."""

from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import pytest

from src.features.labels import generate_departure_labels
from src.models.splitter import chronological_train_test_split, SplitMetadata


def test_small_synthetic_hand_checkable_split():
    # 20 hours total: 0..19
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    dates = [base_time + pd.Timedelta(hours=i) for i in range(20)]
    
    # 2 relays: Relay1 always present, Relay2 absent at hours 5 and 14
    rows = []
    for d in dates:
        rows.append({"fingerprint": "R1" + "0"*38, "consensus_hour": d})
        if d not in [dates[5], dates[14]]:
            rows.append({"fingerprint": "R2" + "0"*38, "consensus_hour": d})
            
    df = pd.DataFrame(rows)
    
    # Generate labels for H=4
    labels_df = generate_departure_labels(df, horizons=[4])
    full_df = pd.concat([df, labels_df], axis=1)
    
    # Hand calculation:
    # Latest snapshot in dataset: hour 19.
    # For H=4, snapshot t is eligible iff t + 4h <= hour 19 -> t in hours 0..15 (16 eligible timestamps).
    # Hours 16, 17, 18, 19 have t + 4h > 19 -> censored (4 censored timestamps).
    #
    # With train_fraction = 0.5:
    # 16 eligible timestamps * 0.5 = 8 timestamps in training: hours 0..7.
    # t_train_end = hour 7.
    # Gap is (hour 7, hour 7 + 4h] = (hour 7, hour 11], i.e. hours 8, 9, 10, 11 (4 gap timestamps).
    # Test timestamps are strictly > hour 11: hours 12, 13, 14, 15 (4 test timestamps).
    
    train_df, test_df, meta = chronological_train_test_split(full_df, horizon=4, train_fraction=0.5)
    
    assert meta.n_train_timestamps == 8
    assert meta.n_gap_timestamps == 4
    assert meta.n_test_timestamps == 4
    assert meta.n_censored_timestamps == 4
    
    assert meta.t_train_start == "2026-07-01 00:00:00"
    assert meta.t_train_end == "2026-07-01 07:00:00"
    assert meta.t_gap_start == "2026-07-01 07:00:00"
    assert meta.t_gap_end == "2026-07-01 11:00:00"
    assert meta.t_test_start == "2026-07-01 12:00:00"
    assert meta.t_test_end == "2026-07-01 15:00:00"
    
    # Strict leakage test: max train label lookahead is hour 7 + 4h = hour 11.
    # Min test snapshot is hour 12.
    # 11 < 12 -> zero overlap!
    max_train_lookahead = pd.to_datetime(meta.t_train_end) + pd.Timedelta(hours=4)
    min_test_snapshot = pd.to_datetime(meta.t_test_start)
    assert max_train_lookahead < min_test_snapshot


def test_chronological_split_no_overlap_and_gap():
    # 100 consecutive consensus hours
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    dates = [base_time + pd.Timedelta(hours=i) for i in range(100)]
    
    df = pd.DataFrame([{"fingerprint": "RELAY" + "0"*35, "consensus_hour": d} for d in dates])
    labels_df = generate_departure_labels(df, horizons=[6, 24])
    full_df = pd.concat([df, labels_df], axis=1)
    
    # Test for H=6
    train_6, test_6, meta_6 = chronological_train_test_split(full_df, horizon=6, train_fraction=0.6)
    
    # 1. No overlap between training and testing timestamps
    train_ts_6 = set(train_6["consensus_hour"].unique())
    test_ts_6 = set(test_6["consensus_hour"].unique())
    assert train_ts_6.isdisjoint(test_ts_6)
    
    # 2. Maximum training label lookahead is strictly before minimum test timestamp
    max_train_ts_6 = max(train_ts_6)
    min_test_ts_6 = min(test_ts_6)
    assert max_train_ts_6 + pd.Timedelta(hours=6) < min_test_ts_6

    # 3. Test for H=24
    train_24, test_24, meta_24 = chronological_train_test_split(full_df, horizon=24, train_fraction=0.6)
    train_ts_24 = set(train_24["consensus_hour"].unique())
    test_ts_24 = set(test_24["consensus_hour"].unique())
    assert train_ts_24.isdisjoint(test_ts_24)
    
    max_train_ts_24 = max(train_ts_24)
    min_test_ts_24 = min(test_ts_24)
    assert max_train_ts_24 + pd.Timedelta(hours=24) < min_test_ts_24


def test_censored_rows_excluded_from_splits():
    # Censored rows must not appear in train_df or test_df
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    dates = [base_time + pd.Timedelta(hours=i) for i in range(30)]
    
    df = pd.DataFrame([{"fingerprint": "RELAY" + "0"*35, "consensus_hour": d} for d in dates])
    labels_df = generate_departure_labels(df, horizons=[6])
    full_df = pd.concat([df, labels_df], axis=1)
    
    train_df, test_df, meta = chronological_train_test_split(full_df, horizon=6, train_fraction=0.6)
    
    assert not train_df["label_6h"].isna().any()
    assert not test_df["label_6h"].isna().any()
    assert (train_df["censored_6h"] == False).all()
    assert (test_df["censored_6h"] == False).all()


def test_split_class_balance_tracking():
    # Verify metadata correctly tracks positive, negative counts and prevalence
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    dates = [base_time + pd.Timedelta(hours=i) for i in range(50)]
    
    rows = []
    for d in dates:
        # R1 always stays
        rows.append({"fingerprint": "R1" + "0"*38, "consensus_hour": d})
        # R2 absent at hours 5 and 35
        if d not in [dates[5], dates[35]]:
            rows.append({"fingerprint": "R2" + "0"*38, "consensus_hour": d})
            
    df = pd.DataFrame(rows)
    labels_df = generate_departure_labels(df, horizons=[6])
    full_df = pd.concat([df, labels_df], axis=1)
    
    train_df, test_df, meta = chronological_train_test_split(full_df, horizon=6, train_fraction=0.6)
    
    assert meta.train_pos_labels + meta.train_neg_labels == len(train_df)
    assert meta.test_pos_labels + meta.test_neg_labels == len(test_df)
    assert 0.0 <= meta.train_prevalence <= 1.0
    assert 0.0 <= meta.test_prevalence <= 1.0
