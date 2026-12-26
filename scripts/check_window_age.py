"""Do two features hurt because they measure the dataset rather than the relay?

``time_since_first_seen`` and ``restart_count`` count from 1 July, when the data begins. A relay that
has run for years looks new in July, and in August every relay shows values never seen in training.

The choice is made inside the training period only: fit on its first 70%, compare on the rest. The
chosen feature set is then fitted on the whole training period and scored once on the test period.
Needs data/processed/features.parquet from run_real_data.py.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.models.evaluation import compute_evaluation_metrics
from src.models.gradient_boosting import HistGradientBoostingModel
from src.models.logistic import LogisticRegressionModel
from src.models.splitter import chronological_train_test_split
from src.models.trainer import FEATURE_COLUMNS
from src.utils.constants import HORIZONS

WINDOW_AGE = ["time_since_first_seen", "restart_count"]
SETS = {"all_features": FEATURE_COLUMNS,
        "without_window_age": [c for c in FEATURE_COLUMNS if c not in WINDOW_AGE]}
MODELS = {"hist_gradient_boosting": HistGradientBoostingModel, "logistic_regression": LogisticRegressionModel}


def fit_and_score(model, columns, train, test, label):
    fitted = MODELS[model]().fit(train[columns], train[label].to_numpy(float))
    return compute_evaluation_metrics(test[label].to_numpy(float), fitted.predict_proba(test[columns]))


def main():
    out = {}
    for h in HORIZONS:
        label = f"label_{h}h"
        table = pd.read_parquet("data/processed/features.parquet",
                                columns=["consensus_hour", *FEATURE_COLUMNS, label, f"censored_{h}h"])
        train, test, _ = chronological_train_test_split(table, h)
        del table
        # Every third hour is enough to compare feature sets.
        early, late, _ = chronological_train_test_split(train[train["consensus_hour"].dt.hour % 3 == 0], h, 0.7)
        out[f"{h}h"] = {}
        for model in MODELS:
            inside = {name: fit_and_score(model, cols, early, late, label)["pr_auc"] for name, cols in SETS.items()}
            chosen = max(inside, key=inside.get)
            result = {"pr_auc_inside_training_period": inside, "chosen": chosen}
            if chosen != "all_features":
                result["test"] = fit_and_score(model, SETS[chosen], train, test, label)
            out[f"{h}h"][model] = result
            print(h, model, json.dumps(result), flush=True)
        del train, test, early, late
    Path("results/tables/window_age_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
