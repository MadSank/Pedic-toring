"""Unit tests for synthetic demonstration data generator and experiment provenance tracking."""

import re
import tempfile
from pathlib import Path
import pandas as pd
import pytest

from src.data.synthetic import (
    generate_synthetic_relay_timeline,
    generate_and_cache_synthetic_timeline,
)
from src.utils.provenance import (
    create_provenance_record,
    load_provenance_record,
)

FINGERPRINT_REGEX = re.compile(r"^[0-9A-F]{40}$")


def test_generate_synthetic_timeline_structure():
    # Small synthetic set: 50 relays across 48 hours
    df = generate_synthetic_relay_timeline(
        num_relays=50,
        num_hours=48,
        random_seed=42,
        simulate_missing_hour=True,
    )
    
    # 1. Non-empty
    assert not df.empty
    
    # 2. Strict labeling: EVERY single record must have data_source == 'synthetic'
    assert "data_source" in df.columns
    assert (df["data_source"] == "synthetic").all()
    
    # 3. Schema consistency
    expected_cols = [
        "fingerprint", "nickname", "consensus_hour", "bandwidth",
        "flag_stable", "flag_guard", "flag_exit", "flag_fast",
        "flag_running", "flag_valid", "address", "or_port", "data_source"
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing expected column {col}"
        
    # 4. Fingerprint format: 40-char uppercase hex
    sample_fps = df["fingerprint"].unique()
    assert len(sample_fps) == 50
    for fp in sample_fps:
        assert FINGERPRINT_REGEX.match(fp), f"Fingerprint {fp} is not 40-hex"
        
    # 5. Dtypes
    assert df["bandwidth"].dtype == "int32"
    assert pd.api.types.is_datetime64_any_dtype(df["consensus_hour"])


def test_synthetic_diversity_and_missing_hour():
    df = generate_synthetic_relay_timeline(
        num_relays=60,
        num_hours=48,
        random_seed=42,
        simulate_missing_hour=True,
    )
    
    # Flags must exhibit diversity (not all True or all False)
    assert 0.0 < df["flag_stable"].mean() < 1.0
    assert 0.0 < df["flag_guard"].mean() < 1.0
    assert 0.0 < df["flag_exit"].mean() < 1.0
    
    # Missing hour simulation: 48 total hours - 1 missing = 47 distinct hours
    assert df["consensus_hour"].nunique() == 47


def test_provenance_record_creation_and_serialization(tmp_path: Path):
    # 1. Synthetic provenance
    synth_df = pd.DataFrame({
        "consensus_hour": pd.date_range("2026-07-01", periods=10, freq="1h"),
        "fingerprint": ["A" * 40] * 10,
        "data_source": ["synthetic"] * 10,
    })
    prov_synth = create_provenance_record("synthetic", df=synth_df, random_seed=42)
    assert prov_synth.is_synthetic is True
    assert prov_synth.data_source == "synthetic"
    assert prov_synth.total_consensus_hours == 10
    assert "stem" in prov_synth.package_versions
    
    prov_file = tmp_path / "provenance.json"
    prov_synth.save(prov_file)
    assert prov_file.exists()
    
    loaded = load_provenance_record(prov_file)
    assert loaded.is_synthetic is True
    assert loaded.random_seed == 42
    assert loaded.total_consensus_hours == 10

    # 2. Real provenance
    prov_real = create_provenance_record(
        "real",
        archive_names=["consensuses-2026-07.tar.xz", "consensuses-2026-08.tar.xz"],
        missing_hours=["2026-07-16 19:00:00"],
    )
    assert prov_real.is_synthetic is False
    assert prov_real.data_source == "real_tor_collector"
    assert "2026-07-16 19:00:00" in prov_real.missing_hours
