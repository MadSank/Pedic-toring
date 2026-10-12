"""Page 3: Model Evaluation, Deciles & Calibration Analysis."""

from pathlib import Path
import streamlit as st
import pandas as pd

from dashboard.components.sidebar import render_sidebar
from dashboard.components.charts import (
    plot_model_comparison_bar,
    plot_risk_deciles_calibration,
)
from dashboard.components.tables import render_metrics_table, render_deciles_table

horizon = render_sidebar()

st.title("📈 Model Evaluation & Calibration Analysis")
st.caption(f"Comprehensive evaluation for the {horizon}-Hour forecasting horizon (H={horizon}h).")

tables_dir = Path("results/tables")
metrics_file = tables_dir / f"metrics_summary_{horizon}h.csv"

if not metrics_file.exists():
    st.error(f"Metrics table not found for H={horizon}h at `{metrics_file}`. Run `scripts/train_models.py` first.")
    st.stop()

metrics_df = pd.read_csv(metrics_file)

# 1. Performance Overview Table
st.markdown("### 1. Comparative Forecasting Performance")
render_metrics_table(metrics_df)

# Bar chart
fig_bar = plot_model_comparison_bar(metrics_df, horizon=horizon)
st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# 2. Risk Decile Calibration
st.markdown("### 2. Risk Decile Calibration Analysis (D1 to D10)")
st.caption(
    "Relays are ranked strictly by predicted departure risk into 10 equal groups. "
    "A well-calibrated model shows monotonically increasing departure rates from D1 to D10."
)

model_choices = {
    "HistGradientBoosting": f"deciles_hist_gradient_boosting_{horizon}h.csv",
    "Logistic Regression": f"deciles_logistic_regression_{horizon}h.csv",
    "Stable Flag Baseline": f"deciles_stable_flag_baseline_{horizon}h.csv",
    "Session Length Baseline": f"deciles_session_length_baseline_{horizon}h.csv",
    "7-day Uptime Baseline": f"deciles_uptime_7d_baseline_{horizon}h.csv",
}

selected_model_name = st.selectbox("Select Model to Inspect Deciles:", options=list(model_choices.keys()))
decile_file = tables_dir / model_choices[selected_model_name]

if decile_file.exists():
    deciles_df = pd.read_csv(decile_file)
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig_calib = plot_risk_deciles_calibration(deciles_df, selected_model_name, horizon=horizon)
        st.plotly_chart(fig_calib, use_container_width=True)
    with c2:
        st.markdown(f"**Decile Partitioning Summary ({selected_model_name})**")
        render_deciles_table(deciles_df)
else:
    st.warning(f"Deciles table `{decile_file}` not found.")

st.divider()

# 3. Discrimination vs Calibration Callout
st.markdown("### 3. Discrimination vs. Probability Calibration")
st.markdown(r"""
> [!NOTE]
> **Key Methodological Finding from the Research Paper:**
> 
> - **Ranking Discrimination (PR-AUC / ROC-AUC):** Simple heuristics like 7-day rolling uptime achieve high ROC-AUC ($~0.81$ on 6h), meaning they rank stable relays ahead of volatile relays reasonably well.
> - **Probability Calibration (Brier Score):** However, baseline heuristics produce **uncalibrated probabilities**. For example, the `StableFlagBaseline` predicts absolute certainty ($0.0$ or $1.0$). On the 24-hour horizon, 40.13% of Stable relays departed, causing the Stable-flag baseline to suffer a higher (worse) Brier score ($0.32369$) than predicting the constant base rate ($0.24006$).
> - **Machine learning models (HistGradientBoosting & Logistic Regression)** achieve both superior ranking discrimination **and** calibrated probabilities, making them suitable for weighting path selection via $(1 - \hat{p}_i)^\alpha$.
""")
