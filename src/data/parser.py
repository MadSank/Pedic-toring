"""Parses Tor network status consensus documents using stem into structured DataFrames."""

import os
import re
import tarfile
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Iterator
import pandas as pd
from tqdm import tqdm
from stem.descriptor import parse_file, DocumentHandler

logger = logging.getLogger(__name__)

CONSENSUS_FILENAME_PATTERN = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-consensus"
)


def extract_archive(
    archive_path: Path,
    extract_to: Path,
    overwrite: bool = False,
) -> List[Path]:
    """
    Extracts consensus files from a .tar.xz archive into extract_to directory.
    Uses safe extraction preventing path traversal.
    """
    archive_path = Path(archive_path)
    extract_to = Path(extract_to)
    extract_to.mkdir(parents=True, exist_ok=True)
    
    extracted_files: List[Path] = []
    
    logger.info(f"Opening archive {archive_path}...")
    with tarfile.open(archive_path, "r:xz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and "consensus" in m.name]
        logger.info(f"Archive contains {len(members)} consensus documents.")
        
        for member in tqdm(members, desc=f"Extracting {archive_path.name}"):
            # Flatten to just the filename (e.g. 2026-07-01-00-00-00-consensus)
            base_filename = Path(member.name).name
            target_file = extract_to / base_filename
            
            if target_file.exists() and not overwrite and target_file.stat().st_size > 0:
                extracted_files.append(target_file)
                continue
                
            f_in = tar.extractfile(member)
            if f_in is not None:
                with open(target_file, "wb") as f_out:
                    f_out.write(f_in.read())
                extracted_files.append(target_file)
                
    return sorted(extracted_files)


def parse_timestamp_from_filename(filename: str) -> Optional[datetime]:
    """Extracts UTC datetime from a consensus filename like 2026-07-01-00-00-00-consensus."""
    match = CONSENSUS_FILENAME_PATTERN.search(filename)
    if match:
        year, month, day, hour, minute, second = map(int, match.groups())
        return datetime(year, month, day, hour, minute, second)
    return None


def parse_consensus_file(file_path: Path) -> List[Dict[str, Any]]:
    """
    Parses a single Tor consensus document using stem.
    
    Returns a list of relay status dictionaries.
    """
    file_path = Path(file_path)
    records: List[Dict[str, Any]] = []
    
    # Fallback timestamp from filename
    filename_ts = parse_timestamp_from_filename(file_path.name)
    
    try:
        with open(file_path, "rb") as f:
            raw_bytes = f.read()
        if b"\r\n" in raw_bytes:
            raw_bytes = raw_bytes.replace(b"\r\n", b"\n")
            
        import io
        entries = parse_file(
            io.BytesIO(raw_bytes),
            descriptor_type="network-status-consensus-3 1.0",
            document_handler=DocumentHandler.ENTRIES,
        )
        for entry in entries:
            # Use valid_after from the document header if available, otherwise filename timestamp
            doc_ts = getattr(getattr(entry, "document", None), "valid_after", None)
            consensus_time = doc_ts or filename_ts
            
            flags = set(getattr(entry, "flags", []) or [])
            bw = getattr(entry, "bandwidth", None)
            if bw is None:
                bw = 0
            
            records.append({
                "fingerprint": getattr(entry, "fingerprint", None),
                "nickname": getattr(entry, "nickname", None),
                "consensus_hour": consensus_time,
                "bandwidth": int(bw),
                "flag_stable": "Stable" in flags,
                "flag_guard": "Guard" in flags,
                "flag_exit": "Exit" in flags,
                "flag_fast": "Fast" in flags,
                "flag_running": "Running" in flags,
                "flag_valid": "Valid" in flags,
                "address": getattr(entry, "address", None),
                "or_port": getattr(entry, "or_port", None),
            })
    except Exception as exc:
        logger.error(f"Error parsing consensus file {file_path}: {exc}")
        
    return records


def parse_consensus_directory(
    directory: Path,
    batch_size: int = 100,
) -> pd.DataFrame:
    """
    Parses all consensus documents in a directory into a single sorted DataFrame.
    Processes in batches to avoid large memory accumulation.
    """
    directory = Path(directory)
    consensus_files = sorted([
        f for f in directory.iterdir()
        if f.is_file() and ("consensus" in f.name) and not f.name.endswith(".part")
    ])
    
    if not consensus_files:
        logger.warning(f"No consensus files found in {directory}")
        return pd.DataFrame()
        
    logger.info(f"Parsing {len(consensus_files)} consensus documents from {directory}...")
    
    dfs: List[pd.DataFrame] = []
    current_records: List[Dict[str, Any]] = []
    
    for i, file_path in enumerate(tqdm(consensus_files, desc="Parsing consensuses")):
        file_records = parse_consensus_file(file_path)
        current_records.extend(file_records)
        
        if (i + 1) % batch_size == 0 or (i + 1) == len(consensus_files):
            if current_records:
                batch_df = pd.DataFrame(current_records)
                # Optimize dtypes
                batch_df["consensus_hour"] = pd.to_datetime(batch_df["consensus_hour"])
                batch_df["bandwidth"] = batch_df["bandwidth"].astype("int32")
                batch_df["flag_stable"] = batch_df["flag_stable"].astype(bool)
                batch_df["flag_guard"] = batch_df["flag_guard"].astype(bool)
                batch_df["flag_exit"] = batch_df["flag_exit"].astype(bool)
                batch_df["flag_fast"] = batch_df["flag_fast"].astype(bool)
                batch_df["flag_running"] = batch_df["flag_running"].astype(bool)
                batch_df["flag_valid"] = batch_df["flag_valid"].astype(bool)
                dfs.append(batch_df)
                current_records.clear()

    if not dfs:
        return pd.DataFrame()
        
    full_df = pd.concat(dfs, ignore_index=True)
    full_df.sort_values(by=["consensus_hour", "fingerprint"], inplace=True)
    full_df.reset_index(drop=True, inplace=True)
    
    logger.info(f"Finished parsing. Total relay records: {len(full_df):,}")
    return full_df


def parse_consensus_archive(
    archive_path: Path,
    extracted_dir: Path,
    batch_size: int = 100,
) -> pd.DataFrame:
    """Extracts and parses a .tar.xz monthly archive."""
    extracted_files = extract_archive(archive_path, extracted_dir)
    return parse_consensus_directory(extracted_dir, batch_size=batch_size)
