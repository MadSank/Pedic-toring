"""Page 6: Reliability vs. Anonymity Trade-off Explorer."""

from pathlib import Path
import streamlit as st
import pandas as pd

from dashboard.components.sidebar import render_sidebar
from dashboard.components.charts import (
    plot_tradeoff_scatter,
    plot_circuit_failure_vs_alpha,
)

horizon = render_sidebar()

st.title("⚖️ Reliability vs. Anonymity Trade-off Frontier")
st.caption(f"Explore Pareto-optimal relay selection configurations for horizon H={horizon}h.")

tables_dir = Path("results/tables")
sim_file = tables_dir / f"circuit_simulation_summary_{horizon}h.csv"

if not sim_file.exists():
    st.error(f"Circuit simulation summary not found for H={horizon}h. Please run simulation first.")
    st.stop()

sim_df = pd.read_csv(sim_file)

# 1. Main Trade-off Frontier Scatter Plot
st.markdown("### 1. The Reliability–Anonymity Frontier")
st.caption("Lower failure probability (y-axis) is more reliable. Lower entropy loss (x-axis) is more anonymous.")

fig_scatter = plot_tradeoff_scatter(sim_df, horizon=horizon)
st.plotly_chart(fig_scatter, use_container_width=True)

st.divider()

# 2. Failure Rate vs Alpha Curve
st.markdown("### 2. Circuit Failure Reduction Across α Values")
fig_fail = plot_circuit_failure_vs_alpha(sim_df, horizon=horizon)
st.plotly_chart(fig_fail, use_container_width=True)

st.divider()

# 3. Summary Table
st.markdown("### 3. Comprehensive Trade-off Summary Table")

display_df = sim_df.copy()
display_df["Policy"] = display_df["policy"].str.replace("_", " ").str.title()
display_df["α"] = display_df["alpha"].astype(int)
display_df["Circuit Failure Rate"] = display_df["circuit_failure_rate"].apply(lambda v: f"{v:.2%}")
display_df["Failure Reduction"] = display_df["relative_reduction_pct"].apply(lambda v: f"{v:.1f}%")
display_df["Shannon Entropy (bits)"] = display_df["entropy_bits"].apply(lambda v: f"{v:.3f}")
display_df["Entropy Loss (bits)"] = display_df["entropy_loss_bits"].apply(lambda v: f"{v:.3f}")
display_df["Effective Relays (2^H)"] = display_df["effective_candidates"].apply(lambda v: f"{v:.1f}")

cols = ["Policy", "α", "Circuit Failure Rate", "Failure Reduction", "Shannon Entropy (bits)", "Entropy Loss (bits)", "Effective Relays (2^H)"]
st.dataframe(display_df[cols], hide_index=True, use_container_width=True)
