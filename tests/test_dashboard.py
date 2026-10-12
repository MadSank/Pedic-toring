"""Deterministic unit tests for Streamlit dashboard components and chart rendering."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from dashboard.components.sidebar import get_dataset_provenance, check_artifact_status
from dashboard.components.charts import (
    plot_model_comparison_bar,
    plot_risk_deciles_calibration,
    plot_circuit_failure_vs_alpha,
    plot_entropy_vs_alpha,
    plot_tradeoff_scatter,
    plot_relay_timeseries,
)


def test_sidebar_provenance_and_artifact_detection():
    source_name, is_synthetic, meta = get_dataset_provenance()
    assert isinstance(source_name, str)
    assert isinstance(is_synthetic, bool)
    
    status = check_artifact_status()
    assert isinstance(status, dict)
    assert "metrics_6h" in status
    assert "metrics_24h" in status


def test_plot_model_comparison_bar_returns_figure():
    df = pd.DataFrame({
        "model": ["hist_gradient_boosting", "logistic_regression", "stable_flag_baseline"],
        "pr_auc": [0.695, 0.717, 0.418],
        "roc_auc": [0.810, 0.808, 0.668],
        "brier_score": [0.169, 0.146, 0.390],
    })
    fig = plot_model_comparison_bar(df, horizon=6)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 3  # 3 metric traces


def test_plot_risk_deciles_calibration_returns_figure():
    df = pd.DataFrame({
        "decile": [f"D{i+1}" for i in range(10)],
        "observed_prevalence": np.linspace(0.1, 0.8, 10),
        "mean_predicted_risk": np.linspace(0.1, 0.8, 10),
    })
    fig = plot_risk_deciles_calibration(df, model_name="HistGradientBoosting", horizon=6)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2  # bar + line


def test_plot_simulation_and_tradeoff_figures():
    df = pd.DataFrame({
        "horizon": [6, 6, 6],
        "policy": ["bandwidth", "risk_weighted", "stable_only"],
        "alpha": [0.0, 4.0, 0.0],
        "circuit_failure_rate": [0.42, 0.32, 0.35],
        "relative_reduction_pct": [0.0, 23.8, 16.7],
        "entropy_bits": [6.5, 6.0, 5.5],
        "entropy_loss_bits": [0.0, 0.5, 1.0],
        "effective_candidates": [90.5, 64.0, 45.2],
    })

    fig_fail = plot_circuit_failure_vs_alpha(df, horizon=6)
    assert isinstance(fig_fail, go.Figure)

    fig_ent = plot_entropy_vs_alpha(df, horizon=6)
    assert isinstance(fig_ent, go.Figure)

    fig_trade = plot_tradeoff_scatter(df, horizon=6)
    assert isinstance(fig_trade, go.Figure)


def test_plot_relay_timeseries_returns_figure():
    df = pd.DataFrame({
        "consensus_hour": pd.date_range("2026-07-01", periods=10, freq="1h"),
        "bw": [1000.0] * 10,
    })
    fig = plot_relay_timeseries(df, fp="A" * 40)
    assert isinstance(fig, go.Figure)


def test_streamlit_app_renders_headless():
    from streamlit.testing.v1 import AppTest
    app_path = Path(__file__).parent.parent / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path))
    at.run()
    assert not at.exception


