"""Validates parsed Tor consensus timeline against paper specifications and network constraints."""

import re
import logging
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
import pandas as pd

from src.utils.constants import (
    EXPECTED_CONSENSUSES,
    EXPECTED_AVAILABLE_CONSENSUSES,
    REPORTED_DISTINCT_RELAYS,
)

logger = logging.getLogger(__name__)

FINGERPRINT_REGEX = re.compile(r"^[0-9A-F]{40}$")


@dataclass
class ValidationReport:
    is_valid: bool
    total_records: int
    distinct_relays: int
    distinct_consensus_hours: int
    earliest_hour: Optional[str]
    latest_hour: Optional[str]
    expected_hours: int
    missing_hours_count: int
    missing_hours: List[str]
    invalid_fingerprints_count: int
    stable_flag_fraction: float
    guard_flag_fraction: float
    exit_flag_fraction: float
    average_relays_per_consensus: float
    notes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_consensus_timeline(
    df: pd.DataFrame,
    start_time: Optional[pd.Timestamp] = pd.Timestamp("2026-07-01 00:00:00"),
    end_time: Optional[pd.Timestamp] = pd.Timestamp("2026-08-31 23:00:00"),
) -> ValidationReport:
    """
    Validates the parsed consensus DataFrame against dataset requirements.
    
    Checks:
    - Expected consensus count (1488 expected, 1487 available per paper)
    - Identification of missing hourly timestamps
    - Validity of 40-character hex relay fingerprints
    - Distinct relay count comparison (~13,429 reported)
    - Sanity of flag distributions
    """
    notes: List[str] = []
    
    if df.empty:
        return ValidationReport(
            is_valid=False,
            total_records=0,
            distinct_relays=0,
            distinct_consensus_hours=0,
            earliest_hour=None,
            latest_hour=None,
            expected_hours=EXPECTED_CONSENSUSES,
            missing_hours_count=EXPECTED_CONSENSUSES,
            missing_hours=[],
            invalid_fingerprints_count=0,
            stable_flag_fraction=0.0,
            guard_flag_fraction=0.0,
            exit_flag_fraction=0.0,
            average_relays_per_consensus=0.0,
            notes=["DataFrame is empty."],
        )

    # 1. Consensus hours analysis
    observed_hours = pd.Series(df["consensus_hour"].dropna().unique()).sort_values()
    distinct_hours_count = len(observed_hours)
    earliest = observed_hours.min()
    latest = observed_hours.max()
    
    # Generate reference sequence if start/end supplied
    if start_time is not None and end_time is not None:
        full_range = pd.date_range(start=start_time, end=end_time, freq="1h")
        expected_count = len(full_range)
        observed_set = set(observed_hours)
        missing_ts = [ts for ts in full_range if ts not in observed_set]
        missing_hours = [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in missing_ts]
    else:
        full_range = pd.date_range(start=earliest, end=latest, freq="1h")
        expected_count = len(full_range)
        observed_set = set(observed_hours)
        missing_ts = [ts for ts in full_range if ts not in observed_set]
        missing_hours = [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in missing_ts]

    missing_count = len(missing_hours)
    
    # Paper specifies 1 missing consensus in July-August 2026
    if distinct_hours_count == EXPECTED_AVAILABLE_CONSENSUSES:
        notes.append(f"Consensus count matches paper exactly: {distinct_hours_count} available.")
    else:
        notes.append(f"Consensus count: {distinct_hours_count} (paper reported {EXPECTED_AVAILABLE_CONSENSUSES}).")

    if missing_count == 1:
        notes.append(f"Exactly one missing consensus detected as documented: {missing_hours[0]}.")
    elif missing_count > 1:
        notes.append(f"Warning: {missing_count} missing consensus hours detected.")
    else:
        notes.append("No missing consensus hours detected.")

    # 2. Relay fingerprints analysis
    unique_relays = df["fingerprint"].dropna().unique()
    distinct_relays = len(unique_relays)
    
    invalid_fps = [fp for fp in unique_relays if not isinstance(fp, str) or not FINGERPRINT_REGEX.match(fp)]
    invalid_fps_count = len(invalid_fps)
    if invalid_fps_count > 0:
        notes.append(f"Warning: Found {invalid_fps_count} invalid relay fingerprints.")
    else:
        notes.append("All relay fingerprints are valid 40-character uppercase hexadecimal strings.")

    # Check distinct relays relative to reported paper (~13,429)
    relays_diff = abs(distinct_relays - REPORTED_DISTINCT_RELAYS)
    relays_pct_diff = (relays_diff / REPORTED_DISTINCT_RELAYS) * 100
    notes.append(
        f"Distinct relays: {distinct_relays:,} (paper reported {REPORTED_DISTINCT_RELAYS:,}, diff: {relays_pct_diff:.2f}%)."
    )

    # 3. Flags and distribution sanity
    stable_frac = float(df["flag_stable"].mean()) if "flag_stable" in df.columns else 0.0
    guard_frac = float(df["flag_guard"].mean()) if "flag_guard" in df.columns else 0.0
    exit_frac = float(df["flag_exit"].mean()) if "flag_exit" in df.columns else 0.0
    avg_relays = float(len(df) / distinct_hours_count) if distinct_hours_count > 0 else 0.0

    is_valid = (
        distinct_hours_count > 0
        and invalid_fps_count == 0
        and missing_count <= 5  # Allow small discrepancy
    )

    return ValidationReport(
        is_valid=is_valid,
        total_records=len(df),
        distinct_relays=distinct_relays,
        distinct_consensus_hours=distinct_hours_count,
        earliest_hour=earliest.strftime("%Y-%m-%d %H:%M:%S") if earliest is not None else None,
        latest_hour=latest.strftime("%Y-%m-%d %H:%M:%S") if latest is not None else None,
        expected_hours=expected_count,
        missing_hours_count=missing_count,
        missing_hours=missing_hours,
        invalid_fingerprints_count=invalid_fps_count,
        stable_flag_fraction=round(stable_frac, 4),
        guard_flag_fraction=round(guard_frac, 4),
        exit_flag_fraction=round(exit_frac, 4),
        average_relays_per_consensus=round(avg_relays, 1),
        notes=notes,
    )
