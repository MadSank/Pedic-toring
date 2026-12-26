"""Run the whole study on the real Tor archives with little memory (about 3 GB at the peak).

    python scripts/download_data.py          # about 55 MB from the Tor Project
    python scripts/run_real_data.py --overwrite

Same split, models, policies and output files as ``run_experiments.py``. It adds two checks:
95% intervals from resampling whole test days, and a fair rival for the model: 7-day uptime raised to
a power, compared at the same loss of anonymity.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts.run_experiments import get_software_environment
from src.data.compact import build_features, combine, read_archive
from src.models.trainer import train_and_evaluate_horizon
from src.simulation.circuit import calculate_circuit_failure
from src.simulation.entropy import compute_distribution_entropy
from src.simulation.policies import compute_policy_weights
from src.simulation.tradeoff import run_circuit_simulation_for_horizon
from src.utils.constants import ALPHA_VALUES, HORIZONS, RANDOM_SEED

IDENTITY = "real_tor_collector"
UPTIME_POWERS = [1, 2, 4, 8, 16, 32, 64, 128]


def say(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def load(raw_dir: Path, cache: Path):
    if cache.exists():
        with np.load(cache) as saved:
            return {k: saved[k] for k in saved.files}
    archives = sorted(raw_dir.glob("consensuses-*.tar.xz"))
    if not archives:
        sys.exit("No archives in data/raw. Run: python scripts/download_data.py")
    with ProcessPoolExecutor(2) as pool:
        data = combine(pool.map(read_archive, archives))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **data)
    return data


def day_intervals(y, scores, days, rounds=500):
    """95% intervals for PR-AUC and its lead over the best simple rule, resampling whole days."""
    # Average precision per resample is slow on millions of rows, so use 1,000 score bins.
    unique_days, day = np.unique(days, return_inverse=True)
    rng = np.random.default_rng(RANDOM_SEED)
    draws = np.stack([np.bincount(rng.integers(0, len(unique_days), len(unique_days)),
                                  minlength=len(unique_days)) for _ in range(rounds)])
    values = {}
    for name, score in scores.items():
        edges = np.unique(np.quantile(score, np.linspace(0, 1, 1001)))
        b = np.searchsorted(edges, score)
        size = (len(unique_days), len(edges) + 1)
        hits = np.bincount(day * size[1] + b, weights=y, minlength=size[0] * size[1]).reshape(size)
        total = np.bincount(day * size[1] + b, minlength=size[0] * size[1]).reshape(size)
        h = np.cumsum((draws @ hits)[:, ::-1], axis=1)
        t = np.cumsum((draws @ total)[:, ::-1], axis=1)
        precision = np.divide(h, t, out=np.zeros_like(h), where=t > 0)
        gain = np.diff(np.concatenate([np.zeros((rounds, 1)), h], axis=1), axis=1)
        values[name] = (precision * gain).sum(1) / h[:, -1]
    out = {name: np.round(np.quantile(v, [0.025, 0.975]), 4).tolist() for name, v in values.items()}
    simple = max((n for n in scores if n.endswith("baseline")), key=lambda n: values[n].mean())
    lead = values["hist_gradient_boosting"] - values[simple]
    return {"days": len(unique_days), "pr_auc_95": out, "best_simple_rule": simple,
            "boosting_lead_95": np.round(np.quantile(lead, [0.025, 0.975]), 4).tolist()}


def uptime_frontier(test, horizon):
    """Failure and anonymity when selection uses bandwidth x uptime^k, with no model at all."""
    rows = []
    for stamp, group in test.groupby("consensus_hour"):
        bw, up = group["bw"].to_numpy(float), group["availability_7d"].to_numpy(float)
        y = group[f"label_{horizon}h"].to_numpy(float)
        for k in UPTIME_POWERS:
            pi = compute_policy_weights(bw=bw, availability_7d=up ** k, policy="uptime_7d")
            rows.append((stamp, k, calculate_circuit_failure(pi, y)["circuit_failure_rate"],
                         compute_distribution_entropy(pi)["entropy"]))
    frame = pd.DataFrame(rows, columns=["consensus_hour", "power", "circuit_failure_rate", "entropy_bits"])
    return frame.groupby("power")[["circuit_failure_rate", "entropy_bits"]].mean().reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--cache", type=Path, default=Path("data/processed/relay_compact.npz"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--only-read", action="store_true", help="Read the archives, save them compactly and stop")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    tables = args.results_dir / "tables"
    if not args.only_read and not args.overwrite and list(tables.glob("metrics_summary_*.csv")):
        sys.exit(f"{tables} already has results. Add --overwrite to replace them.")

    started = datetime.now(timezone.utc)
    saved = args.cache.with_name("features.parquet")
    data = load(args.raw_dir, args.cache)
    hours = np.unique(data["hour"])
    full = np.arange(hours[0], hours[-1] + 1)
    absent = [str(pd.Timestamp(int(h), unit="h")) for h in np.setdiff1d(full, hours)]
    provenance = {"is_synthetic": False, "source": "Tor CollecTor", "relay_hours": len(data["relay"]),
                  "relays": len(data["names"]), "consensuses": len(hours), "hours_without_consensus": absent}
    say(json.dumps(provenance))
    if args.only_read:
        return

    matrix = build_features(data, HORIZONS, [pd.Timestamp(a) for a in absent])
    del data
    matrix["data_source"] = pd.Categorical([IDENTITY] * len(matrix))
    matrix.drop(columns="relay").to_parquet(saved, index=False)
    say(f"features ready: {len(matrix):,} rows")
    columns = [c for c in matrix if c != "relay" and not c.startswith(("label_", "censored_"))]
    del matrix

    metrics, simulations, checks = {}, {}, {}
    for h in HORIZONS:
        # Read only this horizon's columns back, to keep memory low.
        part = pd.read_parquet(saved, columns=columns + [f"label_{h}h", f"censored_{h}h"])
        result = train_and_evaluate_horizon(part, h, results_dir=args.results_dir)
        for name, model in result.models.items():
            say(f"{h}h {name}: {model.metrics}")
        first = pd.Timestamp(result.split_metadata.t_test_start)
        keep = (part["consensus_hour"] >= first) & ~part[f"censored_{h}h"]
        test = part.loc[keep, ["consensus_hour", "bw", "flag_stable", "availability_7d", f"label_{h}h"]]
        del part
        scores = {name: m.test_predictions for name, m in result.models.items()}
        y = test[f"label_{h}h"].to_numpy(float)
        assert abs(average_precision_score(y, scores["hist_gradient_boosting"])
                   - result.models["hist_gradient_boosting"].metrics["pr_auc"]) < 1e-4
        checks[f"{h}h"] = day_intervals(y, scores, test["consensus_hour"].dt.floor("D").to_numpy())
        say(f"{h}h intervals: {checks[f'{h}h']}")
        summary, _, _ = run_circuit_simulation_for_horizon(
            test, h, scores["hist_gradient_boosting"], ALPHA_VALUES,
            dataset_identity=IDENTITY, results_dir=args.results_dir)
        frontier = uptime_frontier(test, h)
        frontier.round(6).to_csv(tables / f"uptime_power_frontier_{h}h.csv", index=False)
        say("\n" + summary[["policy", "alpha", "circuit_failure_rate", "relative_reduction_pct",
                             "entropy_loss_bits", "effective_candidates"]].to_string(index=False))
        say("uptime^k\n" + frontier.to_string(index=False))
        metrics[f"{h}h"] = result.to_summary_table().to_dict("records")
        simulations[f"{h}h"] = summary.to_dict("records")
        del result, scores, test

    manifest = {
        "run_timestamp_utc": started.isoformat(),
        "duration_seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 1),
        "dataset_identity": IDENTITY, "provenance": provenance, "horizons": HORIZONS,
        "alpha_values": ALPHA_VALUES, "random_seed": RANDOM_SEED,
        "software_environment": get_software_environment(), "model_metrics": metrics,
        "day_resampling": checks, "circuit_simulation_summary": simulations,
    }
    (tables / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    say("done")


if __name__ == "__main__":
    main()
