"""Dashboard UI components and reusable widgets."""

from dashboard.components.sidebar import render_sidebar
from dashboard.components.charts import (
    plot_model_comparison_bar,
    plot_risk_deciles_calibration,
    plot_circuit_failure_vs_alpha,
    plot_entropy_vs_alpha,
    plot_tradeoff_scatter,
    plot_relay_timeseries,
)
from dashboard.components.tables import render_metrics_table, render_deciles_table

__all__ = [
    "render_sidebar",
    "plot_model_comparison_bar",
    "plot_risk_deciles_calibration",
    "plot_circuit_failure_vs_alpha",
    "plot_entropy_vs_alpha",
    "plot_tradeoff_scatter",
    "plot_relay_timeseries",
    "render_metrics_table",
    "render_deciles_table",
]
