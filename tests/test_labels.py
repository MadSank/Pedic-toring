"""Deterministic unit tests for departure label generation over horizons H in {6, 24}."""

import pandas as pd
import numpy as np
import pytest

from src.features.labels import generate_departure_labels


def test_relay_present_throughout_horizon():
    # 15 consecutive consensus hours: 0..14
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    dates = [base_time + pd.Timedelta(hours=i) for i in range(15)]
    
    # Relay Alpha is present in all 15 hours
    df = pd.DataFrame([{"fingerprint": "ALPHA" + "0"*35, "consensus_hour": d} for d in dates])
    
    labels = generate_departure_labels(df, horizons=[6])
    res = pd.concat([df, labels], axis=1)
    
    # For hours 0 through 8, the 6-hour lookahead window is within the 14-hour dataset
    # In each case, Alpha is present in all 6 hours -> label MUST BE 0.0
    for i in range(9):
        assert res.iloc[i]["label_6h"] == 0.0
        assert res.iloc[i]["censored_6h"] == False


def test_relay_absent_from_one_published_consensus():
    # 10 consecutive hours: 0..9
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    dates = [base_time + pd.Timedelta(hours=i) for i in range(10)]
    
    # Relay Beta is present at all hours EXCEPT hour 3 (absent at hour 3)
    # Another relay Omega is present at all hours so hour 3 IS published in the network
    rows = []
    for d in dates:
        rows.append({"fingerprint": "OMEGA" + "0"*35, "consensus_hour": d})
        if d != dates[3]:
            rows.append({"fingerprint": "BETA" + "0"*36, "consensus_hour": d})
            
    df = pd.DataFrame(rows)
    labels = generate_departure_labels(df, horizons=[6])
    res = pd.concat([df, labels], axis=1)
    beta_res = res[res["fingerprint"] == "BETA" + "0"*36].sort_values("consensus_hour")
    
    # At t=0: lookahead window is (0, 6], which includes published hour 3 where Beta was absent!
    # Therefore, label MUST BE 1.0!
    row_t0 = beta_res[beta_res["consensus_hour"] == base_time].iloc[0]
    assert row_t0["label_6h"] == 1.0
    assert row_t0["censored_6h"] == False

    # At t=1: window is (1, 7], includes hour 3 -> label 1.0
    row_t1 = beta_res[beta_res["consensus_hour"] == base_time + pd.Timedelta(hours=1)].iloc[0]
    assert row_t1["label_6h"] == 1.0

    # At t=2: window is (2, 8], includes hour 3 -> label 1.0
    row_t2 = beta_res[beta_res["consensus_hour"] == base_time + pd.Timedelta(hours=2)].iloc[0]
    assert row_t2["label_6h"] == 1.0


def test_unpublished_consensus_hour_not_departure():
    # Test that an administrative gap (missing consensus like 2026-07-16 19:00:00)
    # does NOT count as a relay departure.
    # Suppose network consensus at hour 3 was NEVER published by authorities.
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    published_hours = [0, 1, 2, 4, 5, 6, 7, 8, 9]  # 3 is missing network-wide
    
    # Relay Gamma is present in ALL published consensuses
    df = pd.DataFrame([
        {"fingerprint": "GAMMA" + "0"*35, "consensus_hour": base_time + pd.Timedelta(hours=h)}
        for h in published_hours
    ])
    
    labels = generate_departure_labels(df, horizons=[4])
    res = pd.concat([df, labels], axis=1)
    
    # At t=0: window is (0, 4]. Published hours in window are 1, 2, 4.
    # Gamma appeared in all 3 published hours. Gamma did NOT depart!
    row_t0 = res.iloc[0]
    assert row_t0["label_4h"] == 0.0
    assert row_t0["censored_4h"] == False


def test_incomplete_horizon_censored():
    # If t + H > t_max, the row MUST be marked as censored (NaN), never defaulted to 0
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    dates = [base_time + pd.Timedelta(hours=i) for i in range(10)]  # max is hour 9
    
    df = pd.DataFrame([{"fingerprint": "DELTA" + "0"*35, "consensus_hour": d} for d in dates])
    labels = generate_departure_labels(df, horizons=[6])
    res = pd.concat([df, labels], axis=1)
    
    # t_max is hour 9.
    # For t=4: 4 + 6 = 10 > 9 -> CENSORED!
    # For t=5..9: CENSORED!
    for t_idx in range(4, 10):
        row = res.iloc[t_idx]
        assert np.isnan(row["label_6h"]), f"Row at t={t_idx} should be NaN"
        assert row["censored_6h"] == True


def test_separate_6h_and_24h_labels():
    # Relay Epsilon is present continuously from hour 0 to 12.
    # Then Epsilon is absent at hour 13.
    # Then Epsilon returns from hour 14 to 34.
    base_time = pd.Timestamp("2026-07-01 00:00:00")
    all_hours = list(range(35))
    
    rows = []
    for h in all_hours:
        # Background relay Omega present at all hours so all 35 hours are published
        rows.append({"fingerprint": "OMEGA" + "0"*35, "consensus_hour": base_time + pd.Timedelta(hours=h)})
        # Epsilon absent only at hour 13
        if h != 13:
            rows.append({"fingerprint": "EPSILON" + "0"*33, "consensus_hour": base_time + pd.Timedelta(hours=h)})
            
    df = pd.DataFrame(rows)
    labels = generate_departure_labels(df, horizons=[6, 24])
    res = pd.concat([df, labels], axis=1)
    eps_res = res[res["fingerprint"] == "EPSILON" + "0"*33].sort_values("consensus_hour")
    
    # Consider snapshot at t=0:
    # 6-hour window: (0, 6] -> Epsilon was present at all 6 hours -> label_6h = 0.0!
    # 24-hour window: (0, 24] -> includes hour 13 where Epsilon was absent -> label_24h = 1.0!
    row_t0 = eps_res[eps_res["consensus_hour"] == base_time].iloc[0]
    assert row_t0["label_6h"] == 0.0
    assert row_t0["label_24h"] == 1.0
    assert row_t0["censored_6h"] == False
    assert row_t0["censored_24h"] == False
