"""Deterministic unit tests for feature engineering, session continuity, and temporal safety."""

from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import pytest

from src.features.session import compute_session_features
from src.features.availability import compute_availability_features
from src.features.bandwidth import compute_bandwidth_features
from src.features.flags import compute_flag_features
from src.features.builder import build_feature_matrix


def test_session_features_continuous_and_flapping():
    # Construct manually verifiable relay history
    # Hours 0, 1, 2, 3, 4
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    
    # Relay Alpha: Always present at hours 0, 1, 2, 3, 4
    # Relay Beta: Present at 0, 1; absent at 2; reappears at 3, 4
    data = [
        # Alpha
        {"fingerprint": "ALPHA" + "0"*35, "consensus_hour": base_time + pd.Timedelta(hours=0), "bandwidth": 1000},
        {"fingerprint": "ALPHA" + "0"*35, "consensus_hour": base_time + pd.Timedelta(hours=1), "bandwidth": 1000},
        {"fingerprint": "ALPHA" + "0"*35, "consensus_hour": base_time + pd.Timedelta(hours=2), "bandwidth": 1000},
        {"fingerprint": "ALPHA" + "0"*35, "consensus_hour": base_time + pd.Timedelta(hours=3), "bandwidth": 1000},
        {"fingerprint": "ALPHA" + "0"*35, "consensus_hour": base_time + pd.Timedelta(hours=4), "bandwidth": 1000},
        # Beta
        {"fingerprint": "BETA" + "0"*36, "consensus_hour": base_time + pd.Timedelta(hours=0), "bandwidth": 500},
        {"fingerprint": "BETA" + "0"*36, "consensus_hour": base_time + pd.Timedelta(hours=1), "bandwidth": 500},
        # Beta drops at hour 2!
        {"fingerprint": "BETA" + "0"*36, "consensus_hour": base_time + pd.Timedelta(hours=3), "bandwidth": 500},
        {"fingerprint": "BETA" + "0"*36, "consensus_hour": base_time + pd.Timedelta(hours=4), "bandwidth": 500},
    ]
    df = pd.DataFrame(data)
    
    session_df = compute_session_features(df)
    
    # Check Alpha
    alpha_res = session_df.iloc[:5]
    assert list(alpha_res["session_length"]) == [1, 2, 3, 4, 5]
    assert list(alpha_res["restart_count"]) == [0, 0, 0, 0, 0]
    assert list(alpha_res["time_since_first_seen"]) == [0.0, 1.0, 2.0, 3.0, 4.0]
    
    # Check Beta
    beta_res = session_df.iloc[5:]
    assert list(beta_res["session_length"]) == [1, 2, 1, 2]
    assert list(beta_res["restart_count"]) == [0, 0, 1, 1]
    assert list(beta_res["time_since_first_seen"]) == [0.0, 1.0, 3.0, 4.0]


def test_session_missing_consensus_continuity():
    # Test that an administrative missing consensus does NOT reset session length
    # Suppose consensus at 2026-07-16 19:00:00 is missing
    missing_hour = pd.Timestamp("2026-07-16 19:00:00")
    t_18 = pd.Timestamp("2026-07-16 18:00:00")
    t_20 = pd.Timestamp("2026-07-16 20:00:00")
    
    # Relay Gamma is present at 18:00 and 20:00
    df = pd.DataFrame([
        {"fingerprint": "GAMMA" + "0"*35, "consensus_hour": t_18},
        {"fingerprint": "GAMMA" + "0"*35, "consensus_hour": t_20},
    ])
    
    session_df = compute_session_features(df, missing_consensus_hours={missing_hour})
    # Since 19:00 was missing, this 2-hour gap is continuous!
    assert list(session_df["session_length"]) == [1, 2]
    assert list(session_df["restart_count"]) == [0, 0]

    # If the gap was 3 hours (e.g. 18:00 to 21:00), a published hour (20:00) was missed,
    # so the relay genuinely departed and returned!
    t_21 = pd.Timestamp("2026-07-16 21:00:00")
    df_gap3 = pd.DataFrame([
        {"fingerprint": "GAMMA" + "0"*35, "consensus_hour": t_18},
        {"fingerprint": "GAMMA" + "0"*35, "consensus_hour": t_21},
    ])
    session_gap3 = compute_session_features(df_gap3, missing_consensus_hours={missing_hour})
    assert list(session_gap3["session_length"]) == [1, 1]
    assert list(session_gap3["restart_count"]) == [0, 1]


def test_availability_calculation():
    # 10 consecutive hours
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    hours = [base_time + pd.Timedelta(hours=i) for i in range(10)]
    
    # Relay Alpha present all 10 hours
    # Relay Delta present only at hours 0, 2, 4, 6, 8 (5 out of 10 hours)
    data = []
    for h in hours:
        data.append({"fingerprint": "ALPHA" + "0"*35, "consensus_hour": h})
    for i in [0, 2, 4, 6, 8]:
        data.append({"fingerprint": "DELTA" + "0"*35, "consensus_hour": hours[i]})
        
    df = pd.DataFrame(data)
    avail_df = compute_availability_features(df, window_hours=168)
    
    # Alpha at hour 9 (index 9) was present 10/10 -> 1.0
    alpha_avail_latest = avail_df.iloc[9]["availability_7d"]
    assert np.isclose(alpha_avail_latest, 1.0)
    
    # Delta at hour 8 (last entry) was present 5 out of 9 published hours so far (hours 0..8)
    delta_avail_latest = avail_df.iloc[-1]["availability_7d"]
    assert np.isclose(delta_avail_latest, 5.0 / 9.0)


def test_bandwidth_delta_features():
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    # Relay observed at hour 0 (bw=1000) and hour 24 (bw=2500)
    data = [
        {"fingerprint": "BWRELAY" + "0"*33, "consensus_hour": base_time, "bandwidth": 1000},
        {"fingerprint": "BWRELAY" + "0"*33, "consensus_hour": base_time + pd.Timedelta(hours=24), "bandwidth": 2500},
    ]
    df = pd.DataFrame(data)
    bw_df = compute_bandwidth_features(df)
    
    # Hour 0: delta should be NaN
    assert np.isnan(bw_df.iloc[0]["bw_delta_24h"])
    assert np.isnan(bw_df.iloc[0]["bw_relative_delta_24h"])
    
    # Hour 24: delta = 2500 - 1000 = 1500, rel = 1500 / 1000 = 1.5
    assert np.isclose(bw_df.iloc[1]["bw_delta_24h"], 1500.0)
    assert np.isclose(bw_df.iloc[1]["bw_relative_delta_24h"], 1.5)


def test_temporal_safety_no_leakage():
    # Verify that changing future rows (t+1, t+2) has ZERO effect on features at time t
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    
    df1 = pd.DataFrame([
        {"fingerprint": "TEST" + "0"*36, "nickname": "T1", "consensus_hour": base_time, "bandwidth": 1000, "flag_stable": True},
        {"fingerprint": "TEST" + "0"*36, "nickname": "T1", "consensus_hour": base_time + pd.Timedelta(hours=1), "bandwidth": 1000, "flag_stable": True},
    ])
    
    # df2 has altered future at hour 1
    df2 = pd.DataFrame([
        {"fingerprint": "TEST" + "0"*36, "nickname": "T1", "consensus_hour": base_time, "bandwidth": 1000, "flag_stable": True},
        {"fingerprint": "TEST" + "0"*36, "nickname": "T1", "consensus_hour": base_time + pd.Timedelta(hours=1), "bandwidth": 9999, "flag_stable": False},
    ])
    
    mat1 = build_feature_matrix(df1)
    mat2 = build_feature_matrix(df2)
    
    # Row 0 (time t=0) features MUST BE 100% IDENTICAL across both runs
    row1 = mat1.iloc[0]
    row2 = mat2.iloc[0]
    
    for col in ["session_length", "time_since_first_seen", "restart_count", "availability_7d", "bw", "flag_stable"]:
        assert row1[col] == row2[col], f"Temporal leakage detected on {col}!"


def test_build_feature_matrix_end_to_end():
    from src.data.synthetic import generate_synthetic_relay_timeline
    df_synth = generate_synthetic_relay_timeline(num_relays=25, num_hours=36, random_seed=42)
    mat = build_feature_matrix(df_synth)
    
    assert not mat.empty
    expected_cols = [
        "fingerprint", "nickname", "consensus_hour", "data_source",
        "session_length", "time_since_first_seen", "restart_count",
        "availability_7d", "bw", "bw_delta_24h", "bw_relative_delta_24h",
        "flag_stable", "flag_guard", "flag_exit", "flag_fast",
        "flag_running", "flag_valid"
    ]
    for col in expected_cols:
        assert col in mat.columns
        
    assert (mat["session_length"] >= 1).all()
    assert (mat["time_since_first_seen"] >= 0.0).all()
    assert (mat["restart_count"] >= 0).all()
    assert (mat["availability_7d"] >= 0.0).all() and (mat["availability_7d"] <= 1.0).all()
    assert (mat["data_source"] == "synthetic").all()

