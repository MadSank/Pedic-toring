"""Unit tests for Tor consensus parsing, validation, caching, and mathematical utility functions."""

import tempfile
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import pytest

from src.data.parser import (
    parse_consensus_file,
    parse_consensus_directory,
    parse_timestamp_from_filename,
)
from src.data.validator import validate_consensus_timeline
from src.data.cache import save_timeline, load_timeline
from src.utils.math_utils import (
    normalize_distribution,
    shannon_entropy,
    effective_candidates,
    circuit_failure_probability,
)

# Helper to generate a realistic synthetic Tor consensus document with genuine base64 identities
def create_consensus_text(valid_after_str: str) -> str:
    return f"""network-status-version 3
vote-status consensus
consensus-method 28
valid-after {valid_after_str}
fresh-until 2026-07-01 01:00:00
valid-until 2026-07-01 03:00:00
voting-delay 300 300
known-flags Exit Fast Guard HSDir Running Stable V2Dir Valid

r RelayAlpha ASNFZ4mrze8BI0VniavN7wEjRWc itcuKQ6PuPLJ7m/Oi928WjO2j8g 2026-06-30 23:00:00 192.0.2.1 9001 0
s Fast Guard Running Stable Valid
w Bandwidth=8000

r RelayBeta iavN7wEjRWeJq83vASNFZ4mrze8 itcuKQ6PuPLJ7m/Oi928WjO2j8g 2026-06-30 23:00:00 192.0.2.2 9001 0
s Fast Exit Running Valid
w Bandwidth=4000

r RelayGamma /ty6mHZUMhD+3LqYdlQyEP7cupg itcuKQ6PuPLJ7m/Oi928WjO2j8g 2026-06-30 23:00:00 192.0.2.3 9001 0
s Running
w Bandwidth=500

directory-signature 14C131FFE760FC93F6F364E3D9E73389BF6C5B6D
-----BEGIN SIGNATURE-----
dummy
-----END SIGNATURE-----
"""


def test_parse_timestamp_from_filename():
    filename = "2026-07-01-05-00-00-consensus"
    dt = parse_timestamp_from_filename(filename)
    assert dt == datetime(2026, 7, 1, 5, 0, 0)
    
    invalid = "random_file.txt"
    assert parse_timestamp_from_filename(invalid) is None


def test_parse_consensus_file(tmp_path: Path):
    cons_file = tmp_path / "2026-07-01-00-00-00-consensus"
    cons_file.write_text(create_consensus_text("2026-07-01 00:00:00"), encoding="utf-8")
    
    records = parse_consensus_file(cons_file)
    assert len(records) == 3
    
    # Check RelayAlpha
    alpha = records[0]
    assert alpha["nickname"] == "RelayAlpha"
    assert alpha["fingerprint"] == "0123456789ABCDEF0123456789ABCDEF01234567"
    assert alpha["bandwidth"] == 8000
    assert alpha["flag_stable"] is True
    assert alpha["flag_guard"] is True
    assert alpha["flag_exit"] is False
    assert alpha["consensus_hour"] == datetime(2026, 7, 1, 0, 0, 0)
    assert len(alpha["fingerprint"]) == 40
    
    # Check RelayBeta (Exit, Not Stable)
    beta = records[1]
    assert beta["nickname"] == "RelayBeta"
    assert beta["fingerprint"] == "89ABCDEF0123456789ABCDEF0123456789ABCDEF"
    assert beta["bandwidth"] == 4000
    assert beta["flag_exit"] is True
    assert beta["flag_stable"] is False
    assert beta["flag_guard"] is False

    # Check RelayGamma
    gamma = records[2]
    assert gamma["nickname"] == "RelayGamma"
    assert gamma["fingerprint"] == "FEDCBA9876543210FEDCBA9876543210FEDCBA98"
    assert gamma["bandwidth"] == 500
    assert gamma["flag_stable"] is False


def test_parse_consensus_directory(tmp_path: Path):
    # Create 3 consensus files for consecutive hours
    hours = ["00", "01", "02"]
    for h in hours:
        f = tmp_path / f"2026-07-01-{h}-00-00-consensus"
        f.write_text(create_consensus_text(f"2026-07-01 {h}:00:00"), encoding="utf-8")
        
    df = parse_consensus_directory(tmp_path)
    assert len(df) == 9  # 3 relays * 3 hours
    assert list(df.columns) == [
        "fingerprint", "nickname", "consensus_hour", "bandwidth",
        "flag_stable", "flag_guard", "flag_exit", "flag_fast",
        "flag_running", "flag_valid", "address", "or_port"
    ]
    assert df["consensus_hour"].nunique() == 3
    assert df["bandwidth"].dtype == "int32"
    assert df["flag_stable"].dtype == bool
    assert df["fingerprint"].nunique() == 3


def test_validate_consensus_timeline():
    # Valid timeline with 3 hours
    data = []
    ts_list = [pd.Timestamp("2026-07-01 00:00:00"), pd.Timestamp("2026-07-01 01:00:00"), pd.Timestamp("2026-07-01 02:00:00")]
    for ts in ts_list:
        data.append({
            "fingerprint": "A" * 40,
            "nickname": "RelayA",
            "consensus_hour": ts,
            "bandwidth": 1000,
            "flag_stable": True,
            "flag_guard": True,
            "flag_exit": False,
        })
    df = pd.DataFrame(data)
    
    report = validate_consensus_timeline(
        df,
        start_time=pd.Timestamp("2026-07-01 00:00:00"),
        end_time=pd.Timestamp("2026-07-01 02:00:00"),
    )
    assert report.is_valid is True
    assert report.distinct_consensus_hours == 3
    assert report.missing_hours_count == 0
    assert report.invalid_fingerprints_count == 0


def test_validate_missing_consensus_detection():
    # Intentionally drop hour 01:00:00 to test missing consensus detection
    data = [
        {"fingerprint": "B" * 40, "nickname": "RelayB", "consensus_hour": pd.Timestamp("2026-07-01 00:00:00"), "bandwidth": 500, "flag_stable": False},
        {"fingerprint": "B" * 40, "nickname": "RelayB", "consensus_hour": pd.Timestamp("2026-07-01 02:00:00"), "bandwidth": 500, "flag_stable": False},
    ]
    df = pd.DataFrame(data)
    report = validate_consensus_timeline(
        df,
        start_time=pd.Timestamp("2026-07-01 00:00:00"),
        end_time=pd.Timestamp("2026-07-01 02:00:00"),
    )
    assert report.missing_hours_count == 1
    assert "2026-07-01 01:00:00" in report.missing_hours


def test_validate_invalid_fingerprint():
    # Fingerprint has invalid characters
    data = [
        {"fingerprint": "NOT_A_VALID_HEX_FINGERPRINT", "nickname": "RelayC", "consensus_hour": pd.Timestamp("2026-07-01 00:00:00"), "bandwidth": 500, "flag_stable": False},
    ]
    df = pd.DataFrame(data)
    report = validate_consensus_timeline(df, start_time=None, end_time=None)
    assert report.invalid_fingerprints_count == 1
    assert report.is_valid is False


def test_cache_save_and_load(tmp_path: Path):
    cache_file = tmp_path / "test_timeline.parquet"
    df_orig = pd.DataFrame({
        "fingerprint": ["A" * 40, "B" * 40],
        "consensus_hour": [pd.Timestamp("2026-07-01 00:00:00"), pd.Timestamp("2026-07-01 01:00:00")],
        "bandwidth": np.array([5000, 10000], dtype=np.int32),
        "flag_stable": [True, False],
    })
    
    save_timeline(df_orig, cache_file)
    assert cache_file.exists()
    
    df_loaded = load_timeline(cache_file)
    pd.testing.assert_frame_equal(df_orig, df_loaded)


def test_math_utils_independent_hand_calculations():
    # 1. Normalization
    weights = np.array([100.0, 200.0, 300.0])
    pi = normalize_distribution(weights)
    expected_pi = np.array([1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0])
    np.testing.assert_allclose(pi, expected_pi, rtol=1e-7)
    assert np.isclose(np.sum(pi), 1.0)
    
    # All zero weights fallback to uniform
    zero_weights = np.array([0.0, 0.0, 0.0, 0.0])
    pi_zero = normalize_distribution(zero_weights)
    np.testing.assert_allclose(pi_zero, np.array([0.25, 0.25, 0.25, 0.25]))

    # 2. Shannon Entropy: H = -sum(pi * log2(pi))
    # For uniform over 4 items: H = - 4 * (0.25 * log2(0.25)) = - 4 * (0.25 * -2) = 2.0 bits
    h_4 = shannon_entropy(np.array([0.25, 0.25, 0.25, 0.25]))
    assert np.isclose(h_4, 2.0)
    assert np.isclose(effective_candidates(h_4), 4.0)

    # Hand calculation for 2 items: [0.75, 0.25]
    # H = - (0.75 * log2(0.75) + 0.25 * log2(0.25))
    # log2(3/4) = log2(3) - 2 ~= 1.5849625 - 2 = -0.4150375
    # log2(1/4) = -2
    # H = - (0.75 * -0.4150375 + 0.25 * -2) = - (-0.3112781 - 0.5) = 0.8112781
    h_2 = shannon_entropy(np.array([0.75, 0.25]))
    expected_h2 = - (0.75 * np.log2(0.75) + 0.25 * np.log2(0.25))
    assert np.isclose(h_2, expected_h2)
    assert np.isclose(effective_candidates(h_2), 2.0 ** expected_h2)

    # 3. Circuit Failure: P_fail = 1 - (1 - f)^3
    # If single position failure f = 0.1:
    # P_fail = 1 - (0.9)^3 = 1 - 0.729 = 0.271
    p_fail = circuit_failure_probability(0.1, hops=3)
    assert np.isclose(p_fail, 0.271)
    
    # If f = 0.0: P_fail = 0.0
    assert np.isclose(circuit_failure_probability(0.0), 0.0)
    
    # If f = 1.0: P_fail = 1.0
    assert np.isclose(circuit_failure_probability(1.0), 1.0)
