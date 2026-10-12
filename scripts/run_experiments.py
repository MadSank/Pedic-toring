"""Unified CLI experiment runner for Tor relay departure forecasting and circuit simulation."""

import sys
import argparse
import json
import logging
import platform
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional, List

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import pandas as pd
import numpy as np

from config.experiment_schema import AppConfig
from src.data.synthetic import generate_and_cache_synthetic_timeline
from src.data.cache import load_or_compute_timeline
from src.features.builder import build_feature_matrix
from src.features.labels import generate_departure_labels
from src.models.trainer import train_and_evaluate_horizon, FEATURE_COLUMNS
from src.simulation.tradeoff import run_circuit_simulation_for_horizon
from src.utils.constants import HORIZONS, ALPHA_VALUES, RANDOM_SEED

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("run_experiments")


def load_config(config_path: Path) -> AppConfig:
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
            return AppConfig(**raw)
    return AppConfig()


def get_software_environment() -> dict:
    import sklearn
    import stem
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "scikit_learn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "stem_version": stem.__version__,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run end-to-end Tor relay departure prediction and circuit simulation experiments."
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Explicit path to consensus timeline Parquet file (overrides config)",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=None,
        help="Prediction horizons in hours (e.g., 6 24)",
    )
    parser.add_argument(
        "--alpha-values",
        nargs="+",
        type=float,
        default=None,
        help="Alpha exponents for risk-weighted selection (e.g., 0 1 2 4 8 16 32)",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory to store models, tables, and metadata",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Force synthetic demonstration mode",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing experiment results",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    cfg = load_config(config_path)

    results_dir = Path(args.results_dir)
    tables_dir = results_dir / "tables"
    models_dir = results_dir / "models"

    # 1. Check overwrite protection
    if not args.overwrite and tables_dir.exists():
        existing_metrics = list(tables_dir.glob("metrics_summary_*.csv"))
        if existing_metrics:
            logger.warning(
                f"Previous experiment results found in {tables_dir}. "
                "To prevent accidental loss of reported runs, execution stopped. "
                "Specify --overwrite to re-run and overwrite existing results."
            )
            sys.exit(0)

    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 2. Resolve dataset
    horizons = args.horizons or cfg.experiment.horizons
    alpha_vals = args.alpha_values or cfg.experiment.alpha_values
    seed = cfg.experiment.random_seed

    timeline_df = None
    data_source_identity = "unspecified"

    if args.dataset:
        dataset_file = Path(args.dataset)
        if not dataset_file.exists():
            logger.error(f"Specified dataset file not found: {dataset_file}")
            sys.exit(1)
        timeline_df = pd.read_parquet(dataset_file)
    elif args.synthetic or cfg.data.source == "synthetic":
        synth_file = Path(cfg.data.synthetic_dir) / "synthetic_timeline.parquet"
        if not synth_file.exists():
            logger.info("Generating synthetic demonstration dataset...")
            synth_file = generate_and_cache_synthetic_timeline(
                target_dir=Path(cfg.data.synthetic_dir),
                random_seed=seed,
            )
        timeline_df = pd.read_parquet(synth_file)
    else:
        # Check real processed data
        proc_file = Path(cfg.data.processed_dir) / "relay_timeline.parquet"
        if proc_file.exists():
            timeline_df = pd.read_parquet(proc_file)
        else:
            logger.warning(
                f"Real processed dataset `{proc_file}` not found. "
                "Falling back to synthetic demonstration mode..."
            )
            synth_file = Path(cfg.data.synthetic_dir) / "synthetic_timeline.parquet"
            if not synth_file.exists():
                synth_file = generate_and_cache_synthetic_timeline(
                    target_dir=Path(cfg.data.synthetic_dir),
                    random_seed=seed,
                )
            timeline_df = pd.read_parquet(synth_file)

    if "data_source" in timeline_df.columns:
        data_source_identity = str(timeline_df["data_source"].iloc[0])
    else:
        data_source_identity = "real_tor_collector"
        timeline_df["data_source"] = data_source_identity

    logger.info(
        f"Loaded timeline with {len(timeline_df):,} records. "
        f"Data provenance: {data_source_identity.upper()}."
    )

    # 3. Build features & labels
    logger.info("Computing leak-free feature matrix...")
    features_df = build_feature_matrix(timeline_df)

    logger.info(f"Computing departure labels for horizons {horizons}...")
    labels_df = generate_departure_labels(timeline_df, horizons=horizons)

    combined_matrix = pd.concat([features_df, labels_df], axis=1)

    # 4. Execute Horizon Experiments
    experiment_results = {}
    circuit_results = {}

    start_time = datetime.now(timezone.utc)

    for H in horizons:
        logger.info(f"\n==================================================")
        logger.info(f"STAGE 1: MODEL TRAINING & EVALUATION (H={H}h)")
        logger.info(f"==================================================")

        exp_res = train_and_evaluate_horizon(
            feature_matrix=combined_matrix,
            horizon=H,
            train_fraction=cfg.experiment.train_fraction,
            random_seed=seed,
            results_dir=results_dir,
            save_artifacts=True,
        )
        experiment_results[H] = exp_res

        # Retrieve test set and HGB model predictions for circuit simulation
        hgb_model = exp_res.models["hist_gradient_boosting"]
        hgb_test_preds = hgb_model.test_predictions

        # Re-derive test_df aligned with test_predictions
        from src.models.splitter import chronological_train_test_split
        _, test_df, _ = chronological_train_test_split(
            combined_matrix,
            horizon=H,
            train_fraction=cfg.experiment.train_fraction,
        )

        logger.info(f"\n==================================================")
        logger.info(f"STAGE 2: CIRCUIT RELIABILITY SIMULATION (H={H}h)")
        logger.info(f"==================================================")

        sim_summary, sim_hourly, sim_meta = run_circuit_simulation_for_horizon(
            test_df=test_df,
            horizon=H,
            p_hat=hgb_test_preds,
            alpha_values=alpha_vals,
            random_seed=seed,
            dataset_identity=data_source_identity,
            results_dir=results_dir,
            save_artifacts=True,
        )
        circuit_results[H] = sim_summary

    end_time = datetime.now(timezone.utc)
    duration_sec = (end_time - start_time).total_seconds()

    # 5. Persist unified run manifest
    manifest = {
        "run_timestamp_utc": start_time.isoformat(),
        "duration_seconds": round(duration_sec, 2),
        "dataset_identity": data_source_identity,
        "horizons": horizons,
        "alpha_values": alpha_vals,
        "random_seed": seed,
        "software_environment": get_software_environment(),
        "model_metrics": {
            f"{H}h": exp_res.to_summary_table().to_dict(orient="records")
            for H, exp_res in experiment_results.items()
        },
        "circuit_simulation_summary": {
            f"{H}h": sim_summary.to_dict(orient="records")
            for H, sim_summary in circuit_results.items()
        },
    }

    manifest_path = tables_dir / "run_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    logger.info(f"Saved run manifest to {manifest_path}")

    # 6. Console Report
    print("\n" + "=" * 80)
    print("EXPERIMENTAL PIPELINE EXECUTION SUMMARY")
    print(f"Data Provenance: {data_source_identity.upper()} | Seed: {seed} | Runtime: {duration_sec:.1f}s")
    print("=" * 80)

    for H in horizons:
        print(f"\n[HORIZON H={H}h FORECASTING METRICS]")
        print(experiment_results[H].to_summary_table().to_string(index=False))

        print(f"\n[HORIZON H={H}h CIRCUIT RELIABILITY vs. ANONYMITY]")
        sim_view = circuit_results[H][["policy", "alpha", "circuit_failure_rate", "relative_reduction_pct", "entropy_bits", "entropy_loss_bits", "effective_candidates"]]
        print(sim_view.to_string(index=False))

    print("\n" + "=" * 80)
    print("Artifacts generated and saved to results/ directory successfully.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
