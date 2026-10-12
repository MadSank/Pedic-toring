"""Page 1: Overview, Dataset Provenance & Timeline Validation."""

import json
from pathlib import Path
import streamlit as st
import pandas as pd

from dashboard.components.sidebar import render_sidebar, get_dataset_provenance

horizon = render_sidebar()

st.title("📊 Project Overview & Dataset Provenance")
st.caption("Chronological consensus validation, missing hour handling, and dataset timeline.")

source_name, is_synthetic, meta = get_dataset_provenance()

if is_synthetic:
    st.warning("⚠️ **Demonstration Mode: Synthetic Data Active**\n\n"
               "This session is running on synthetic relay observations. "
               "Metrics and simulation outputs are for software architecture demonstration.")
else:
    st.success(f"✅ **Genuine Tor Archive Active:** {source_name}")

st.markdown("### 1. Dataset Timeline & Physical Archives")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Target Period", "July–August 2026", "62 Days")
c2.metric("Expected Slots", "1,488 Hours", "24 hrs × 62 days")
c3.metric("Available Consensuses", "1,487 Consensuses", "1 Missing Authority Hour")
c4.metric("Documented Missing Hour", "2026-07-16 19:00 UTC", "Zero Duplicate Hours")

with st.expander("🔍 Missing Consensus Protocol & Administrative Gap Policy", expanded=False):
    st.markdown("""
    **Methodological Rule:**
    - On **2026-07-16 at 19:00:00 UTC**, Tor directory authorities did not reach consensus, leaving an unissued consensus slot.
    - **Session Continuity:** Relays present at 18:00 and 20:00 are treated as continuously online; their session lengths do NOT reset.
    - **Departure Labels:** An unissued consensus slot is NOT counted as a relay absence. Only absence from an *actually published* consensus counts as a departure.
    - **Rolling Availability:** The 7-day denominator uses the number of actually published consensuses (e.g. 167 rather than 168), preventing false downtime penalties.
    """)

st.divider()

st.markdown("### 2. Chronological Train / Gap / Test Split Boundaries")

split_6h_file = Path("results/tables/split_metadata_6h.json")
split_24h_file = Path("results/tables/split_metadata_24h.json")

split_data = []
for h, p in [(6, split_6h_file), (24, split_24h_file)]:
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
            split_data.append({
                "Horizon": f"{h}-Hour (H={h}h)",
                "Train Period": f"{d.get('t_train_start')} → {d.get('t_train_end')}",
                "Gap Window": f"{d.get('t_gap_start')} → {d.get('t_gap_end')} ({d.get('gap_hours')}h)",
                "Test Period": f"{d.get('t_test_start')} → {d.get('t_test_end')}",
                "Train Samples": f"{d.get('n_train_samples', 0):,}",
                "Test Samples": f"{d.get('n_test_samples', 0):,}",
                "Train Prevalence": f"{d.get('train_prevalence', 0):.1%}",
                "Test Prevalence": f"{d.get('test_prevalence', 0):.1%}",
            })

if split_data:
    st.dataframe(pd.DataFrame(split_data), hide_index=True, use_container_width=True)
else:
    st.info("Split metadata files not found. Run model training to view split details.")

st.divider()

st.markdown("### 3. Pipeline Architecture & Methodological Guardrails")

st.markdown("""
| Stage | Component | Methodological Safeguard |
|---|---|---|
| **0. Raw Ingestion** | Tor CollecTor Archive (`.tar.xz`) | Normalized byte parser to prevent Windows CRLF descriptor corruption |
| **1. Feature Engineering** | Historical Session Tracker | Strictly causal; features at snapshot $t$ only inspect observations $\\le t$ |
| **2. Departure Labels** | Lookahead Window $(t, t+H]$ | Boundary censoring: samples with $t+H > t_{\\max}$ excluded from evaluation |
| **3. Dataset Split** | Chronological Partitioning | Strict $H$-hour gap $(t_{\\text{train}}, t_{\\text{train}} + H]$ prevents label lookahead leakage |
| **4. Supervised Models** | LR Pipeline & HistGradientBoosting | Preprocessing (imputation, scaling) fitted strictly on $X_{\\text{train}}$ only |
| **5. Path Simulation** | 3-Hop Circuit Reliability | Vectorized probability calculation comparing 5 selection policies across $\\alpha$ |
""")
