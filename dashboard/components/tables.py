"""Formatted table components for dashboard display."""

import pandas as pd
import streamlit as st


def render_metrics_table(metrics_df: pd.DataFrame):
    """
    Renders styled table for model evaluation metrics.
    """
    df = metrics_df.copy()
    model_labels = {
        "hist_gradient_boosting": "HistGradientBoosting",
        "logistic_regression": "Logistic Regression",
        "uptime_7d_baseline": "7-day Uptime Baseline",
        "session_length_baseline": "Session Length Baseline",
        "stable_flag_baseline": "Stable Flag Baseline",
    }
    df["Model / Baseline"] = df["model"].map(lambda m: model_labels.get(m, m))
    df["PR-AUC"] = df["pr_auc"].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "NaN")
    df["ROC-AUC"] = df["roc_auc"].apply(lambda v: f"{v:.4f}" if pd.notna(v) else "NaN")
    df["Brier Score"] = df["brier_score"].apply(lambda v: f"{v:.5f}" if pd.notna(v) else "NaN")
    df["Observed Prevalence"] = df["departure_prevalence"].apply(lambda v: f"{v:.2%}" if pd.notna(v) else "NaN")

    display_cols = ["Model / Baseline", "PR-AUC", "ROC-AUC", "Brier Score", "Observed Prevalence"]
    st.dataframe(df[display_cols], hide_index=True, use_container_width=True)


def render_deciles_table(deciles_df: pd.DataFrame):
    """
    Renders styled table for risk deciles calibration analysis.
    """
    df = deciles_df.copy()
    df["Decile"] = df["decile"]
    df["Relays (N)"] = df["n_samples"].astype(int)
    df["Min Risk (p̂)"] = df["min_predicted_risk"].apply(lambda v: f"{v:.4f}")
    df["Max Risk (p̂)"] = df["max_predicted_risk"].apply(lambda v: f"{v:.4f}")
    df["Mean Risk (p̂)"] = df["mean_predicted_risk"].apply(lambda v: f"{v:.4f}")
    df["Departures"] = df["observed_departures"].astype(int)
    df["Actual Departure Rate"] = df["observed_prevalence"].apply(lambda v: f"{v:.2%}")

    cols = ["Decile", "Relays (N)", "Min Risk (p̂)", "Max Risk (p̂)", "Mean Risk (p̂)", "Departures", "Actual Departure Rate"]
    st.dataframe(df[cols], hide_index=True, use_container_width=True)
