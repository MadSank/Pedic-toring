"""Deterministic unit tests for experiment runner CLI and export workflow."""

import subprocess
import sys
from pathlib import Path
import pandas as pd
import pytest


def test_export_results_script_execution(tmp_path: Path):
    # Create mock metrics and simulation files
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    mock_metrics = pd.DataFrame({
        "model": ["hist_gradient_boosting"],
        "horizon": [6],
        "dataset": ["synthetic"],
        "pr_auc": [0.695],
        "roc_auc": [0.810],
        "brier_score": [0.169],
        "departure_prevalence": [0.318],
    })
    mock_metrics.to_csv(tables_dir / "metrics_summary_6h.csv", index=False)

    mock_sim = pd.DataFrame({
        "horizon": [6, 6],
        "policy": ["bandwidth", "risk_weighted"],
        "alpha": [0.0, 4.0],
        "circuit_failure_rate": [0.42, 0.32],
        "relative_reduction_pct": [0.0, 23.8],
        "entropy_bits": [6.5, 6.0],
        "entropy_loss_bits": [0.0, 0.5],
        "effective_candidates": [90.5, 64.0],
    })
    mock_sim.to_csv(tables_dir / "circuit_simulation_summary_6h.csv", index=False)

    export_dir = tmp_path / "export"

    cmd = [
        sys.executable,
        "scripts/export_results.py",
        "--results-dir",
        str(tmp_path),
        "--export-dir",
        str(export_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert res.returncode == 0
    assert (export_dir / "table_rq1_metrics_6h.tex").exists()
    assert (export_dir / "table_rq2_simulation_6h.tex").exists()
    assert (export_dir / "figure_tradeoff_6h.png").exists()
