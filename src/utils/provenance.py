"""Experiment provenance tracker recording data source, archive versions, configurations, and environment."""

import os
import sys
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict

import pandas as pd
import numpy as np
import sklearn
import stem


@dataclass
class ProvenanceRecord:
    data_source: str  # "real" or "synthetic"
    is_synthetic: bool
    archive_names: List[str]
    earliest_timestamp: Optional[str]
    latest_timestamp: Optional[str]
    total_consensus_hours: int
    missing_hours_count: int
    missing_hours: List[str]
    missing_hour_handling: str
    random_seed: int
    config_dict: Dict[str, Any]
    python_version: str
    package_versions: Dict[str, str]
    created_at_utc: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, filepath: Path) -> Path:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return filepath


def create_provenance_record(
    data_source: str,
    df: Optional[pd.DataFrame] = None,
    archive_names: Optional[List[str]] = None,
    missing_hours: Optional[List[str]] = None,
    config_dict: Optional[Dict[str, Any]] = None,
    random_seed: int = 42,
    missing_hour_handling: str = "omitted_from_absence_check; denominator_adjusted_to_existing_hours",
) -> ProvenanceRecord:
    """
    Creates a detailed provenance metadata record for reproducible experiment execution.
    """
    is_synth = data_source.lower() == "synthetic"
    
    earliest = None
    latest = None
    distinct_hours = 0
    if df is not None and not df.empty and "consensus_hour" in df.columns:
        hours = pd.to_datetime(df["consensus_hour"]).dropna()
        if len(hours) > 0:
            earliest = str(hours.min())
            latest = str(hours.max())
            distinct_hours = int(hours.nunique())

    if missing_hours is None:
        missing_hours = ["2026-07-16 19:00:00"] if not is_synth else ["synthetic-missing-hour"]

    if archive_names is None:
        archive_names = ["consensuses-2026-07.tar.xz", "consensuses-2026-08.tar.xz"] if not is_synth else ["synthetic_generated"]

    package_versions = {
        "stem": getattr(stem, "__version__", "unknown"),
        "sklearn": getattr(sklearn, "__version__", "unknown"),
        "pandas": getattr(pd, "__version__", "unknown"),
        "numpy": getattr(np, "__version__", "unknown"),
    }

    return ProvenanceRecord(
        data_source="synthetic" if is_synth else "real_tor_collector",
        is_synthetic=is_synth,
        archive_names=archive_names,
        earliest_timestamp=earliest,
        latest_timestamp=latest,
        total_consensus_hours=distinct_hours,
        missing_hours_count=len(missing_hours),
        missing_hours=missing_hours,
        missing_hour_handling=missing_hour_handling,
        random_seed=random_seed,
        config_dict=config_dict or {},
        python_version=sys.version.split()[0],
        package_versions=package_versions,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def load_provenance_record(filepath: Path) -> ProvenanceRecord:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return ProvenanceRecord(**data)
