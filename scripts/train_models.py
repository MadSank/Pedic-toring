"""Model training and evaluation entry point for Tor relay departure forecasting."""

import sys
import argparse
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from src.features.builder import build_feature_matrix
from src.features.labels import generate_departure_labels
from src.models.trainer import train_and_evaluate_horizon

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("train_models")


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate Tor relay departure forecasting models and baselines."
    )
    parser.add_argument(
        "--dataset",
        default="data/synthetic/synthetic_timeline.parquet",
        help="Path to consensus timeline Parquet file",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory to save models and evaluation tables",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.6,
        help="Fraction of eligible timestamps for training set (default: 0.6)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=[6, 24],
        help="Prediction horizons in hours (default: 6 24)",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        logger.error(f"Dataset file not found: {dataset_path}")
        sys.exit(1)

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading consensus timeline from {dataset_path}...")
    timeline_df = pd.read_parquet(dataset_path)
    data_source = timeline_df["data_source"].iloc[0] if "data_source" in timeline_df.columns else "unspecified"
    logger.info(f"Loaded {len(timeline_df):,} records (Data source: {data_source}).")

    logger.info("Computing engineered features...")
    features_df = build_feature_matrix(timeline_df)

    logger.info(f"Computing departure labels for horizons {args.horizons}...")
    labels_df = generate_departure_labels(timeline_df, horizons=args.horizons)

    combined_matrix = pd.concat([features_df, labels_df], axis=1)

    print("\n" + "=" * 80)
    print(f"EXPERIMENT EXECUTION (Dataset: {data_source}, Random Seed: {args.random_seed})")
    print("=" * 80)

    for H in args.horizons:
        logger.info(f"\n--- Running Training & Evaluation for Horizon H={H}h ---")
        exp_res = train_and_evaluate_horizon(
            feature_matrix=combined_matrix,
            horizon=H,
            train_fraction=args.train_fraction,
            random_seed=args.random_seed,
            results_dir=results_dir,
            save_artifacts=True,
        )

        summary_df = exp_res.to_summary_table()
        print(f"\nResults for H={H}h (Train: {exp_res.split_metadata.t_train_start} to {exp_res.split_metadata.t_train_end}, Test: {exp_res.split_metadata.t_test_start} to {exp_res.split_metadata.t_test_end}):")
        print(summary_df.to_string(index=False))

    logger.info(f"\nAll experiments completed successfully. Artifacts saved in {results_dir.resolve()}.")


if __name__ == "__main__":
    main()
