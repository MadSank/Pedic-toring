"""Does a rule with no model, bandwidth x (7-day uptime)^k, beat the Stable flag and the risk model?

k is chosen on the training period only: the largest power that costs no more anonymity (entropy) than
the Stable flag does there. The first 7 days are skipped, because 7-day uptime is not complete yet.
The rule is then compared on the test period, hour by hour, resampling whole days for the 95% ranges.
Needs data/processed/features.parquet from run_real_data.py.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.simulation.circuit import calculate_circuit_failure
from src.simulation.entropy import compute_distribution_entropy
from src.simulation.policies import compute_policy_weights
from src.utils.constants import HORIZONS, RANDOM_SEED

POWERS = [1, 2, 4, 8, 16, 32, 64, 128]
TABLES = Path("results/tables")


def by_hour(part, label):
    rows = {}
    for hour, g in part.groupby("consensus_hour"):
        bw, up, y = g["bw"].to_numpy(float), g["availability_7d"].to_numpy(float), g[label].to_numpy(float)
        rules = {"stable": compute_policy_weights(bw, flags={"flag_stable": g["flag_stable"].to_numpy()}, policy="stable_only")}
        rules |= {k: compute_policy_weights(bw, availability_7d=up ** k, policy="uptime_7d") for k in POWERS}
        rows[hour] = {(name, what): value for name, pi in rules.items() for what, value in
                      [("failure", calculate_circuit_failure(pi, y)["circuit_failure_rate"]),
                       ("entropy", compute_distribution_entropy(pi)["entropy"])]}
    return pd.DataFrame(rows).T


def day_range(difference):
    days = [g.to_numpy() for _, g in difference.groupby(difference.index.floor("D"))]
    total, count = np.array([d.sum() for d in days]), np.array([len(d) for d in days])
    pick = np.random.default_rng(RANDOM_SEED).integers(0, len(days), (5000, len(days)))
    return np.quantile(total[pick].sum(1) / count[pick].sum(1), [0.025, 0.975])


def main():
    out = {}
    for h in HORIZONS:
        label = f"label_{h}h"
        t = pd.read_parquet("data/processed/features.parquet",
                            columns=["consensus_hour", "bw", "flag_stable", "availability_7d", label]).dropna(subset=[label])
        split = json.loads((TABLES / f"split_metadata_{h}h.json").read_text())
        hour = t["consensus_hour"]
        early = by_hour(t[(hour >= hour.min() + pd.Timedelta(days=7)) & (hour <= split["t_train_end"])], label).mean()
        k = max(p for p in POWERS if early[(p, "entropy")] >= early[("stable", "entropy")])
        late = by_hour(t[hour >= split["t_test_start"]], label)
        model = pd.read_csv(TABLES / f"circuit_simulation_hourly_{h}h.csv", parse_dates=["consensus_hour"])
        model = model[model["policy"] == "risk_weighted"].pivot(index="consensus_hour", columns="alpha", values="circuit_failure_rate")
        best = model.mean().idxmin()
        rule = late[(k, "failure")]
        out[f"{h}h"] = {
            "power_chosen_on_training_period": k,
            "failure": {"uptime_rule": rule.mean(), "stable_flag": late[("stable", "failure")].mean(),
                        "best_risk_weighting": model[best].mean(), "best_risk_alpha": best},
            "entropy_bits": {"uptime_rule": late[(k, "entropy")].mean(), "stable_flag": late[("stable", "entropy")].mean()},
            "uptime_rule_minus_stable_flag_95": day_range(rule - late[("stable", "failure")]).tolist(),
            "uptime_rule_minus_risk_weighting_95": day_range(rule - model[best]).tolist(),
            "stable_flag_minus_risk_weighting_95": day_range(late[("stable", "failure")] - model[best]).tolist(),
        }
        print(h, json.dumps(out[f"{h}h"], indent=1), flush=True)
    (TABLES / "uptime_rule_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
