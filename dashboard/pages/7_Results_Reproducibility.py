"""Page 7: Results Export, Experiment Metadata & Reproducibility."""

import json
from pathlib import Path
import streamlit as st
import pandas as pd

from dashboard.components.sidebar import render_sidebar, get_dataset_provenance
from src.utils.constants import PAPER_REFERENCE_METRICS

horizon = render_sidebar()

st.title("📦 Results, Exports & Reproducibility")
st.caption("Inspect experiment metadata, download machine-readable tables, and review reference targets.")

tables_dir = Path("results/tables")
meta_file = tables_dir / f"experiment_metadata_{horizon}h.json"
sim_meta_file = tables_dir / f"circuit_simulation_metadata_{horizon}h.json"

source_name, is_synthetic, prov_meta = get_dataset_provenance()

# 1. Downloadable Artifacts
st.markdown("### 1. Download Generated Artifacts")

files_to_download = [
    ("Model Metrics Summary (6h)", tables_dir / "metrics_summary_6h.csv"),
    ("Model Metrics Summary (24h)", tables_dir / "metrics_summary_24h.csv"),
    ("Circuit Simulation Summary (6h)", tables_dir / "circuit_simulation_summary_6h.csv"),
    ("Circuit Simulation Summary (24h)", tables_dir / "circuit_simulation_summary_24h.csv"),
    ("Experiment Metadata (6h)", tables_dir / "experiment_metadata_6h.json"),
    ("Experiment Metadata (24h)", tables_dir / "experiment_metadata_24h.json"),
]

cols = st.columns(3)
for idx, (label, fpath) in enumerate(files_to_download):
    col = cols[idx % 3]
    if fpath.exists():
        with open(fpath, "rb") as f:
            col.download_button(
                label=f"📥 {label}",
                data=f.read(),
                file_name=fpath.name,
                mime="text/csv" if fpath.suffix == ".csv" else "application/json",
                use_container_width=True,
            )
    else:
        col.button(f"❌ {label} (Missing)", disabled=True, use_container_width=True)

st.divider()

# 2. Experiment Metadata
st.markdown(f"### 2. Complete Experiment Metadata (H={horizon}h)")

if meta_file.exists():
    with open(meta_file, "r", encoding="utf-8") as f:
        meta_dict = json.load(f)
    st.json(meta_dict)
else:
    st.warning(f"Metadata file `{meta_file}` not found.")

st.divider()

# 3. Paper Reference Comparison
st.markdown("### 3. Comparison with Paper Published Reference Targets")
st.caption(
    "The numbers printed in the paper. This code does not reproduce them on the same two months of data: "
    "see the README. Results on synthetic data only show that the code works."
)

ref_rq1 = PAPER_REFERENCE_METRICS["rq1"].get(horizon, {})
ref_rq2 = PAPER_REFERENCE_METRICS["rq2"].get(horizon, {})

c1, c2 = st.columns(2)
with c1:
    st.markdown("**RQ1 Paper Reference (PR-AUC):**")
    st.write(f"- HistGradientBoosting PR-AUC: **{ref_rq1.get('hgb_pr_auc', 'N/A')}**")
    st.write(f"- Stable-Flag Baseline PR-AUC: **{ref_rq1.get('stable_pr_auc', 'N/A')}**")

with c2:
    st.markdown("**RQ2 Paper Reference (Circuit Failure Rate):**")
    st.write(f"- Bandwidth-only Failure: **{ref_rq2.get('bandwidth_only_failure', 0):.2%}**")
    st.write(f"- Stable-only Failure: **{ref_rq2.get('stable_only_failure', 0):.2%}**")
    st.write(f"- Risk-weighted (α=8) Failure: **{ref_rq2.get('risk_alpha_8_failure', 0):.2%}**")
    st.write(f"- Risk-weighted (α=32) Failure: **{ref_rq2.get('risk_alpha_32_failure', 0):.2%}**")

st.divider()

# 4. Reproducibility Command
st.markdown("### 4. How to Reproduce All Results")
st.code("""
# 1. Activate Virtual Environment
.venv\\Scripts\\activate

# 2. Download the Tor archives (about 55 MB) and run the whole study on them
python scripts/download_data.py
python scripts/run_real_data.py --overwrite

# 3. Launch Research Dashboard
streamlit run dashboard/app.py
""", language="bash")
