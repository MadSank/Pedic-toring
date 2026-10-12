"""Reusable Plotly visualization functions for research dashboards."""

from typing import Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_model_comparison_bar(metrics_df: pd.DataFrame, horizon: int) -> go.Figure:
    """
    Renders grouped bar chart comparing PR-AUC, ROC-AUC, and Brier Score across models.
    """
    df = metrics_df.copy()
    model_labels = {
        "hist_gradient_boosting": "HistGradientBoosting",
        "logistic_regression": "Logistic Regression",
        "uptime_7d_baseline": "7d Uptime Baseline",
        "session_length_baseline": "Session Length Baseline",
        "stable_flag_baseline": "Stable Flag Baseline",
    }
    df["display_name"] = df["model"].map(lambda m: model_labels.get(m, m))

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=df["display_name"],
        y=df["pr_auc"],
        name="PR-AUC (Avg Precision)",
        marker_color="#2b5c8f",
        text=df["pr_auc"].round(3),
        textposition="auto",
    ))

    fig.add_trace(go.Bar(
        x=df["display_name"],
        y=df["roc_auc"],
        name="ROC-AUC",
        marker_color="#00a896",
        text=df["roc_auc"].round(3),
        textposition="auto",
    ))

    fig.add_trace(go.Bar(
        x=df["display_name"],
        y=df["brier_score"],
        name="Brier Score (Lower is better)",
        marker_color="#e63946",
        text=df["brier_score"].round(3),
        textposition="auto",
    ))

    fig.update_layout(
        title=f"Forecasting Model Performance Comparison (H={horizon}h)",
        barmode="group",
        xaxis_title="Forecasting Model / Baseline",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        height=450,
    )
    return fig


def plot_risk_deciles_calibration(deciles_df: pd.DataFrame, model_name: str, horizon: int) -> go.Figure:
    """
    Renders decile calibration chart: Observed Prevalence vs Mean Predicted Risk per decile group.
    """
    df = deciles_df.copy()

    fig = go.Figure()

    # Observed Prevalence bars
    fig.add_trace(go.Bar(
        x=df["decile"],
        y=df["observed_prevalence"],
        name="Observed Departure Prevalence",
        marker_color="#457b9d",
        text=(df["observed_prevalence"] * 100).round(1).astype(str) + "%",
        textposition="auto",
    ))

    # Mean Predicted Risk line
    fig.add_trace(go.Scatter(
        x=df["decile"],
        y=df["mean_predicted_risk"],
        name="Mean Predicted Risk (p̂)",
        mode="lines+markers",
        marker=dict(size=9, color="#e63946"),
        line=dict(width=3, dash="dot"),
    ))

    fig.update_layout(
        title=f"Risk Decile Calibration: {model_name} (H={horizon}h)",
        xaxis_title="Risk Decile (D1 = Lowest Risk, D10 = Highest Risk)",
        yaxis_title="Rate / Probability",
        yaxis=dict(range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        height=420,
    )
    return fig


def plot_circuit_failure_vs_alpha(sim_df: pd.DataFrame, horizon: int) -> go.Figure:
    """
    Renders circuit failure rate vs alpha curves for risk-weighted and baseline policies.
    """
    df = sim_df[sim_df["horizon"] == horizon].copy()

    fig = go.Figure()

    policy_colors = {
        "bandwidth": "#6c757d",
        "stable_only": "#1d3557",
        "uptime_7d": "#457b9d",
        "risk_weighted": "#e63946",
        "risk_stable": "#7209b7",
    }

    policy_labels = {
        "bandwidth": "Bandwidth-proportional",
        "stable_only": "Stable-only",
        "uptime_7d": "7-day Uptime",
        "risk_weighted": "Risk-weighted (π ∝ b·(1-p̂)^α)",
        "risk_stable": "Risk + Stable (π ∝ b·(1-p̂)^α·Stable)",
    }

    # Plot constant baselines as horizontal dashed lines
    for base_p in ["bandwidth", "stable_only", "uptime_7d"]:
        sub = df[(df["policy"] == base_p) & (df["alpha"] == 0.0)]
        if not sub.empty:
            fail_rate = float(sub["circuit_failure_rate"].iloc[0])
            fig.add_hline(
                y=fail_rate,
                line_dash="dash",
                line_color=policy_colors.get(base_p, "#000"),
                annotation_text=f"{policy_labels.get(base_p, base_p)} ({fail_rate:.2%})",
                annotation_position="bottom right",
            )

    # Plot parametric curves
    for p_name in ["risk_weighted", "risk_stable"]:
        sub = df[df["policy"] == p_name].sort_values("alpha")
        if not sub.empty:
            fig.add_trace(go.Scatter(
                x=sub["alpha"],
                y=sub["circuit_failure_rate"],
                name=policy_labels.get(p_name, p_name),
                mode="lines+markers",
                marker=dict(size=8, color=policy_colors.get(p_name, "#000")),
                line=dict(width=2.5),
            ))

    fig.update_layout(
        title=f"3-Hop Circuit Failure Probability vs. Risk Exponent α (H={horizon}h)",
        xaxis_title="Risk Exponent α",
        xaxis=dict(type="linear", tickvals=[0, 1, 2, 4, 8, 16, 32]),
        yaxis_title="Circuit Failure Probability P_fail",
        yaxis=dict(tickformat=".1%"),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=480,
    )
    return fig


def plot_entropy_vs_alpha(sim_df: pd.DataFrame, horizon: int) -> go.Figure:
    """
    Renders Shannon entropy vs alpha curves showing anonymity impact.
    """
    df = sim_df[sim_df["horizon"] == horizon].copy()

    fig = go.Figure()

    policy_colors = {
        "bandwidth": "#6c757d",
        "stable_only": "#1d3557",
        "uptime_7d": "#457b9d",
        "risk_weighted": "#e63946",
        "risk_stable": "#7209b7",
    }

    # Baselines
    for base_p in ["bandwidth", "stable_only"]:
        sub = df[(df["policy"] == base_p) & (df["alpha"] == 0.0)]
        if not sub.empty:
            ent = float(sub["entropy_bits"].iloc[0])
            fig.add_hline(
                y=ent,
                line_dash="dash",
                line_color=policy_colors.get(base_p, "#000"),
                annotation_text=f"{base_p} ({ent:.2f} bits)",
                annotation_position="bottom right",
            )

    # Parametric curves
    for p_name in ["risk_weighted", "risk_stable"]:
        sub = df[df["policy"] == p_name].sort_values("alpha")
        if not sub.empty:
            fig.add_trace(go.Scatter(
                x=sub["alpha"],
                y=sub["entropy_bits"],
                name=f"{p_name}",
                mode="lines+markers",
                marker=dict(size=8, color=policy_colors.get(p_name, "#000")),
                line=dict(width=2.5),
            ))

    fig.update_layout(
        title=f"Relay Selection Shannon Entropy vs. Risk Exponent α (H={horizon}h)",
        xaxis_title="Risk Exponent α",
        xaxis=dict(type="linear", tickvals=[0, 1, 2, 4, 8, 16, 32]),
        yaxis_title="Shannon Entropy H (bits)",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=450,
    )
    return fig


def plot_tradeoff_scatter(sim_df: pd.DataFrame, horizon: int) -> go.Figure:
    """
    Renders the primary research trade-off chart: Circuit Failure Rate vs Entropy Loss.
    """
    df = sim_df[sim_df["horizon"] == horizon].copy()

    fig = go.Figure()

    policy_colors = {
        "bandwidth": "#6c757d",
        "stable_only": "#1d3557",
        "uptime_7d": "#457b9d",
        "risk_weighted": "#e63946",
        "risk_stable": "#7209b7",
    }

    for p_name in df["policy"].unique():
        sub = df[df["policy"] == p_name]
        hover_texts = [
            f"<b>{row['policy']} (α={row['alpha']})</b><br>"
            f"Circuit Failure: {row['circuit_failure_rate']:.2%}<br>"
            f"Entropy Loss: {row['entropy_loss_bits']:.3f} bits<br>"
            f"Effective Candidates: {row['effective_candidates']:.1f}<br>"
            f"Failure Reduction: {row['relative_reduction_pct']:.1f}%"
            for _, row in sub.iterrows()
        ]

        fig.add_trace(go.Scatter(
            x=sub["entropy_loss_bits"],
            y=sub["circuit_failure_rate"],
            mode="markers+text",
            name=p_name,
            text=[f"α={int(a)}" if a > 0 else "" for a in sub["alpha"]],
            textposition="top right",
            hoverinfo="text",
            hovertext=hover_texts,
            marker=dict(size=11, color=policy_colors.get(p_name, "#333")),
        ))

    fig.update_layout(
        title=f"Reliability vs. Anonymity Trade-off Frontier (H={horizon}h)",
        xaxis_title="Entropy Loss ΔH = H_bw - H_policy (bits) [Lower is more anonymous]",
        yaxis_title="Circuit Failure Probability P_fail [Lower is more reliable]",
        yaxis=dict(tickformat=".1%"),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=520,
    )
    return fig


def plot_relay_timeseries(history_df: pd.DataFrame, fp: str) -> go.Figure:
    """
    Renders timeline of bandwidth and presence states for a specific relay.
    """
    df = history_df.sort_values("consensus_hour").copy()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["consensus_hour"],
        y=df["bw"] if "bw" in df.columns else df["bandwidth"],
        name="Consensus Bandwidth (KB/s)",
        mode="lines+markers",
        line=dict(color="#1d3557", width=2),
    ))

    fig.update_layout(
        title=f"Relay Trajectory Timeline (Fingerprint: {fp[:12]}...)",
        xaxis_title="Consensus Hour",
        yaxis_title="Bandwidth Weight (KB/s)",
        template="plotly_white",
        height=380,
    )
    return fig
