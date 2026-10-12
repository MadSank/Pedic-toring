"""Streamlit web dashboard entry point for Tor relay departure forecasting research."""

from pathlib import Path
import streamlit as st
import pandas as pd

from dashboard.components.sidebar import render_sidebar

st.set_page_config(
    page_title="Tor Circuit Protection Dashboard",
    page_icon="🧅",
    layout="wide",
    initial_sidebar_state="expanded",
)

horizon = render_sidebar()

st.title("🧅 Beyond the Stable Flag: Forecasting Tor Relay Departures")
st.subheader("Protecting Long-Lived Circuits Through Machine Learning-Driven Relay Selection")
st.caption("Computer Networks Case Study · IEEE Transactions on Dependable and Secure Computing Replication")

st.markdown("""
### Research Abstract
Long-lived Tor circuits (such as onion services, interactive shells, and long-file transfers) suffer
frequent premature termination due to unannounced relay departures. Tor's native path-selection heuristic
relies solely on the binary `Stable` flag, which merely reflects cumulative historical uptime without
actively forecasting future departure probabilities.

This case study investigates:
1. **RQ1 (Forecasting Accuracy):** Can machine learning models (Gradient Boosting & Regularized Logistic Regression)
   trained on session histories and rolling uptime reliably forecast relay departures across **6-hour** and **24-hour** horizons?
2. **RQ2 (Reliability vs. Anonymity):** When integrating predicted risk into relay selection distributions
   ($\\pi_i \\propto b_i (1 - \\hat{p}_i)^\\alpha$), what is the quantitative trade-off between reducing circuit
   failure and preserving Tor's path selection anonymity (Shannon entropy)?
""")

st.divider()

# Load summary metrics for quick KPI cards
tables_dir = Path("results/tables")
metrics_file = tables_dir / f"metrics_summary_{horizon}h.csv"
sim_file = tables_dir / f"circuit_simulation_summary_{horizon}h.csv"

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

if metrics_file.exists():
    try:
        m_df = pd.read_csv(metrics_file)
        hgb_row = m_df[m_df["model"] == "hist_gradient_boosting"]
        stable_row = m_df[m_df["model"] == "stable_flag_baseline"]

        if not hgb_row.empty:
            pr_auc = float(hgb_row["pr_auc"].iloc[0])
            brier = float(hgb_row["brier_score"].iloc[0])
            prev = float(hgb_row["departure_prevalence"].iloc[0])
            kpi1.metric(f"HGB PR-AUC (H={horizon}h)", f"{pr_auc:.3f}", help="Precision-Recall Area Under Curve")
            kpi2.metric(f"HGB Brier Score", f"{brier:.4f}", help="Probability Calibration Loss (Lower is better)")
            kpi3.metric("Departure Prevalence", f"{prev:.1%}", help="Observed positive class frequency")
        else:
            kpi1.metric("PR-AUC", "N/A")
    except Exception:
        kpi1.metric("Status", "Error reading metrics")
else:
    kpi1.info("Run `python scripts/train_models.py` to populate metrics.")

if sim_file.exists():
    try:
        s_df = pd.read_csv(sim_file)
        bw_row = s_df[(s_df["policy"] == "bandwidth") & (s_df["alpha"] == 0.0)]
        rw8_row = s_df[(s_df["policy"] == "risk_weighted") & (s_df["alpha"] == 8.0)]
        if not bw_row.empty and not rw8_row.empty:
            bw_fail = float(bw_row["circuit_failure_rate"].iloc[0])
            rw8_fail = float(rw8_row["circuit_failure_rate"].iloc[0])
            reduc = float(rw8_row["relative_reduction_pct"].iloc[0])
            kpi4.metric("Failure Reduction (α=8)", f"{reduc:.1f}%", f"{bw_fail:.1%} → {rw8_fail:.1%}")
    except Exception:
        kpi4.metric("Circuit Simulation", "N/A")
else:
    kpi4.info("Run circuit simulation to view failure reduction.")

st.divider()

st.markdown("### 🧭 Case Study Investigation Guide")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("#### 1. [Overview & Provenance](Overview)")
    st.write("Inspect consensus archive statistics, missing hour validation, and train/test splits.")

    st.markdown("#### 2. [Relay Analysis](Relay_Analysis)")
    st.write("Search individual relays to explore availability timelines, session resets, and predicted risk.")

with c2:
    st.markdown("#### 3. [Model Evaluation](Model_Evaluation)")
    st.write("Compare PR-AUC, ROC-AUC, Brier score, and risk deciles (discrimination vs. calibration).")

    st.markdown("#### 4. [Circuit Simulator](Circuit_Simulator)")
    st.write("Test 3-hop circuit construction and run Monte Carlo sampling with confidence intervals.")

with c3:
    st.markdown("#### 5. [Anonymity Analysis](Anonymity_Analysis)")
    st.write("Examine Shannon entropy, effective candidate set sizes ($2^H$), and entropy loss.")

    st.markdown("#### 6. [Trade-off Explorer](Tradeoff_Explorer)")
    st.write("Explore the reliability vs. anonymity Pareto frontier comparing all $\\alpha$ values.")

st.markdown("#### 7. [Results & Reproducibility](Results_Reproducibility)")
st.write("Download machine-readable CSV tables, metadata JSONs, model artifacts, and inspect configurations.")
