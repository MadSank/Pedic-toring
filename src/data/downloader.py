"""Downloads Tor CollecTor consensus archives for specified months."""

import os
import time
import logging
from pathlib import Path
from typing import List, Dict, Optional
import requests
from tqdm import tqdm

from src.utils.constants import COLLECTOR_BASE_URL, TARGET_MONTHS

logger = logging.getLogger(__name__)


def download_collector_archive(
    month: str,
    target_dir: str = "data/raw",
    base_url: str = COLLECTOR_BASE_URL,
    max_retries: int = 3,
    chunk_size: int = 65536,
    timeout: int = 30,
) -> Path:
    """
    Downloads a single monthly archive (consensuses-YYYY-MM.tar.xz) from CollecTor.
    
    Parameters
    ----------
    month : str
        Format 'YYYY-MM', e.g., '2026-07'.
    target_dir : str
        Directory to save the downloaded archive.
    base_url : str
        Base URL for the consensus archives.
    max_retries : int
        Number of retry attempts on transient network failures.
    chunk_size : int
        Streaming chunk size in bytes.
    timeout : int
        HTTP request timeout in seconds.
        
    Returns
    -------
    Path
        Path to the downloaded archive.
    """
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    filename = f"consensuses-{month}.tar.xz"
    url = f"{base_url.rstrip('/')}/{filename}"
    out_path = out_dir / filename
    
    # Check if already downloaded and has substantial size (>1MB)
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        logger.info(f"Archive {filename} already exists at {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB). Skipping download.")
        return out_path

    logger.info(f"Downloading {url} to {out_path}...")
    temp_path = out_dir / f"{filename}.part"
    
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as response:
                if response.status_code == 404:
                    raise FileNotFoundError(f"Archive not found at {url} (HTTP 404).")
                response.raise_for_status()
                
                total_bytes = int(response.headers.get("content-length", 0))
                with open(temp_path, "wb") as f, tqdm(
                    desc=f"Downloading {filename}",
                    total=total_bytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                ) as pbar:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            # Atomic rename after successful download
            if temp_path.exists():
                if out_path.exists():
                    out_path.unlink()
                temp_path.rename(out_path)
            
            logger.info(f"Successfully downloaded {filename} ({out_path.stat().st_size / (1024*1024):.2f} MB).")
            return out_path

        except (requests.RequestException, IOError) as exc:
            logger.warning(f"Attempt {attempt}/{max_retries} failed for {filename}: {exc}")
            if temp_path.exists():
                temp_path.unlink()
            if attempt == max_retries:
                raise RuntimeError(
                    f"Failed to download {filename} after {max_retries} attempts: {exc}"
                ) from exc
            time.sleep(2 ** attempt)

    return out_path


def download_collector_archives(
    months: Optional[List[str]] = None,
    target_dir: str = "data/raw",
) -> Dict[str, Path]:
    """
    Downloads CollecTor consensus archives for multiple months.
    """
    if months is None:
        months = TARGET_MONTHS
        
    downloaded = {}
    for month in months:
        path = download_collector_archive(month, target_dir=target_dir)
        downloaded[month] = path
    return downloaded
