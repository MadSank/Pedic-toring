"""Page 5: Anonymity and Path Diversity Analysis."""

from pathlib import Path
import streamlit as st
import pandas as pd

from dashboard.components.sidebar import render_sidebar
from dashboard.components.charts import plot_entropy_vs_alpha

horizon = render_sidebar()

st.title("🛡️ Anonymity & Selection Diversity Analysis")
st.caption(f"Evaluate candidate set diversity, Shannon entropy, and effective candidates for H={horizon}h.")

tables_dir = Path("results/tables")
sim_file = tables_dir / f"circuit_simulation_summary_{horizon}h.csv"

if not sim_file.exists():
    st.error(f"Circuit simulation summary not found for H={horizon}h. Please run simulation first.")
    st.stop()

sim_df = pd.read_csv(sim_file)

# 1. Entropy vs Alpha Curve
st.markdown("### 1. Shannon Entropy vs. Risk Weighting Exponent α")
fig_ent = plot_entropy_vs_alpha(sim_df, horizon=horizon)
st.plotly_chart(fig_ent, use_container_width=True)

st.divider()

# 2. Diversity Comparison Table
st.markdown("### 2. Path Diversity & Candidate Count Comparison")

display_df = sim_df.copy()
display_df["Policy"] = display_df["policy"].str.replace("_", " ").str.title()
display_df["α Exponent"] = display_df["alpha"].astype(int)
display_df["Shannon Entropy (bits)"] = display_df["entropy_bits"].apply(lambda v: f"{v:.3f}")
display_df["Entropy Loss (bits)"] = display_df["entropy_loss_bits"].apply(lambda v: f"{v:.3f}")
display_df["Effective Relays (2^H)"] = display_df["effective_candidates"].apply(lambda v: f"{v:.1f}")

cols = ["Policy", "α Exponent", "Shannon Entropy (bits)", "Entropy Loss (bits)", "Effective Relays (2^H)"]
st.dataframe(display_df[cols], hide_index=True, use_container_width=True)

st.divider()

# 3. Anonymity Interpretation
st.markdown("### 3. Key Anonymity Findings")
st.markdown("""
- **Selection-Distribution Entropy ($H$):** Measures the information-theoretic uniformity of the path-selection distribution:
  $$H = -\\sum_{i} \\pi_i \\log_2 \\pi_i$$
  *Important Scope Note:* This measures selection-distribution diversity across available relays. It quantifies route choice uniformity, but does not constitute a complete formal anonymity proof against active adversaries performing traffic correlation or Sybil attacks.
- **Effective Candidates ($2^H$):** Quantifies how many equally weighted relays would yield equivalent path selection uncertainty.
- **Controlled Trade-off:** By varying $\\alpha$, network operators can smoothly tune between maximum candidate diversity ($\alpha=0$, bandwidth-only) and maximum reliability ($\alpha=32$).
- **Beating Heuristics:** In many configurations, risk-weighted selection preserves **substantially more effective candidate relays** than the binary Stable-only filter while achieving lower circuit failure rates!
""")
