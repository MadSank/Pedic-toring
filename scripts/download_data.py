"""Standalone CLI script to download and optionally parse Tor CollecTor consensus archives."""

import sys
import argparse
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.downloader import download_collector_archives
from src.data.cache import load_or_compute_timeline
from src.utils.constants import TARGET_MONTHS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("download_data")


def main():
    parser = argparse.ArgumentParser(
        description="Download Tor CollecTor consensus archives for July-August 2026."
    )
    parser.add_argument(
        "--months",
        nargs="+",
        default=TARGET_MONTHS,
        help="Target months (e.g., 2026-07 2026-08)",
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Directory to save raw archives",
    )
    parser.add_argument(
        "--extracted-dir",
        default="data/extracted",
        help="Directory to extract consensus documents",
    )
    parser.add_argument(
        "--processed-dir",
        default="data/processed",
        help="Directory to save processed Parquet timeline",
    )
    parser.add_argument(
        "--parse",
        action="store_true",
        help="Also extract, parse, validate, and cache the downloaded consensuses to Parquet",
    )
    args = parser.parse_args()

    logger.info(f"Starting CollecTor download for months: {args.months}")
    try:
        downloaded = download_collector_archives(
            months=args.months,
            target_dir=args.raw_dir,
        )
        logger.info("Archives downloaded successfully:")
        for month, path in downloaded.items():
            logger.info(f"  - {month}: {path} ({path.stat().st_size / (1024*1024):.2f} MB)")
            
        if args.parse:
            logger.info("Proceeding to extract and parse consensuses...")
            df = load_or_compute_timeline(
                raw_dir=Path(args.raw_dir),
                extracted_dir=Path(args.extracted_dir),
                processed_dir=Path(args.processed_dir),
            )
            logger.info(f"Completed parsing pipeline. Total records: {len(df):,}")

    except Exception as exc:
        logger.error(f"Download or parsing pipeline failed: {exc}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
