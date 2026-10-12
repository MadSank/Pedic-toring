"""Parquet caching layer for parsed Tor relay timeline datasets."""

import logging
from pathlib import Path
from typing import Optional
import pandas as pd

from src.data.parser import parse_consensus_directory, extract_archive
from src.data.validator import validate_consensus_timeline

logger = logging.getLogger(__name__)

DEFAULT_TIMELINE_NAME = "relay_timeline.parquet"


def get_timeline_cache_path(processed_dir: Path = Path("data/processed")) -> Path:
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    return processed_dir / DEFAULT_TIMELINE_NAME


def is_timeline_cached(cache_path: Optional[Path] = None) -> bool:
    path = cache_path or get_timeline_cache_path()
    return path.exists() and path.stat().st_size > 1000


def save_timeline(df: pd.DataFrame, cache_path: Optional[Path] = None) -> Path:
    path = cache_path or get_timeline_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving relay timeline with {len(df):,} records to {path}...")
    df.to_parquet(path, index=False, engine="pyarrow", compression="snappy")
    logger.info(f"Saved successfully ({path.stat().st_size / (1024*1024):.2f} MB).")
    return path


def load_timeline(cache_path: Optional[Path] = None) -> pd.DataFrame:
    path = cache_path or get_timeline_cache_path()
    if not path.exists():
        raise FileNotFoundError(f"Cached timeline not found at {path}")
    logger.info(f"Loading cached relay timeline from {path}...")
    df = pd.read_parquet(path, engine="pyarrow")
    logger.info(f"Loaded {len(df):,} relay records.")
    return df


def load_or_compute_timeline(
    raw_dir: Path = Path("data/raw"),
    extracted_dir: Path = Path("data/extracted"),
    processed_dir: Path = Path("data/processed"),
    force_recompute: bool = False,
) -> pd.DataFrame:
    """
    Returns the parsed relay timeline DataFrame, using local cache if available.
    If not cached or force_recompute is True:
    1. Extracts any .tar.xz archives found in raw_dir into extracted_dir.
    2. Parses all consensus documents from extracted_dir.
    3. Validates and caches to processed_dir.
    """
    raw_dir = Path(raw_dir)
    extracted_dir = Path(extracted_dir)
    processed_dir = Path(processed_dir)
    cache_path = processed_dir / DEFAULT_TIMELINE_NAME
    
    if not force_recompute and is_timeline_cached(cache_path):
        return load_timeline(cache_path)

    # Check for archives in raw_dir
    archives = sorted(list(raw_dir.glob("*.tar.xz")))
    if archives:
        logger.info(f"Found {len(archives)} archives in {raw_dir}. Extracting...")
        for arch in archives:
            extract_archive(arch, extracted_dir)

    # Check extracted directory
    extracted_files = list(extracted_dir.glob("*consensus*"))
    if not extracted_files:
        raise FileNotFoundError(
            f"No consensus files found in {extracted_dir} or {raw_dir}. "
            "Please run downloader first or provide archives."
        )

    # Parse directory
    df = parse_consensus_directory(extracted_dir)
    
    # Validate
    report = validate_consensus_timeline(df)
    logger.info(f"Validation summary: valid={report.is_valid}, {report.distinct_consensus_hours} hours, {report.distinct_relays} relays.")
    for note in report.notes:
        logger.info(f"  * {note}")

    # Cache
    save_timeline(df, cache_path)
    return df
