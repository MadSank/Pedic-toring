"""Sidebar component with dataset provenance status, horizon selector, and artifact status."""

import json
from pathlib import Path
from typing import Dict, Any, Tuple
import streamlit as st


def get_dataset_provenance() -> Tuple[str, bool, Dict[str, Any]]:
    """
    Detects dataset provenance from actual run manifest or cached files and returns (source_name, is_synthetic, metadata).
    """
    manifest_path = Path("results/tables/run_manifest.json")
    if manifest_path.exists():
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            data_id = manifest.get("dataset_identity", "")
            is_synth = "synth" in data_id.lower() or manifest.get("provenance", {}).get("is_synthetic", False)
            source_name = (
                "Synthetic Demonstration Dataset"
                if is_synth
                else "Real Tor CollecTor Archive (July–August 2026)"
            )
            return source_name, is_synth, manifest
        except Exception:
            pass

    synth_prov_path = Path("data/synthetic/provenance.json")
    real_prov_path = Path("data/processed/provenance.json")

    if real_prov_path.exists():
        try:
            with open(real_prov_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return "Real Tor CollecTor Archive (July–August 2026)", False, meta
        except Exception:
            pass

    if synth_prov_path.exists():
        try:
            with open(synth_prov_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return "Synthetic Demonstration Dataset", True, meta
        except Exception:
            pass

    return "No Dataset Loaded", True, {}


def check_artifact_status() -> Dict[str, bool]:
    """
    Checks whether key experimental artifacts are present on disk.
    """
    tables_dir = Path("results/tables")
    models_dir = Path("results/models")
    return {
        "metrics_6h": (tables_dir / "metrics_summary_6h.csv").exists(),
        "metrics_24h": (tables_dir / "metrics_summary_24h.csv").exists(),
        "simulation_6h": (tables_dir / "circuit_simulation_summary_6h.csv").exists(),
        "simulation_24h": (tables_dir / "circuit_simulation_summary_24h.csv").exists(),
        "hgb_model_6h": (models_dir / "hist_gradient_boosting_6h.joblib").exists(),
        "hgb_model_24h": (models_dir / "hist_gradient_boosting_24h.joblib").exists(),
    }


def render_sidebar() -> int:
    """
    Renders common sidebar elements across all dashboard pages.

    Returns
    -------
    int
        Selected prediction horizon (6 or 24).
    """
    st.sidebar.markdown("## 🧅 Tor Relay Forecaster")
    st.sidebar.caption("Beyond the Stable Flag Case Study")

    st.sidebar.divider()

    # 1. Horizon selection
    if "horizon" not in st.session_state:
        st.session_state["horizon"] = 6

    horizon_choice = st.sidebar.radio(
        "**Prediction Horizon (H)**",
        options=[6, 24],
        format_func=lambda h: f"{h}-Hour Horizon (H={h}h)",
        index=0 if st.session_state["horizon"] == 6 else 1,
        help="Forecast relay departures over the next 6 or 24 hours.",
    )
    st.session_state["horizon"] = horizon_choice

    st.sidebar.divider()

    # 2. Data Provenance Indicator
    source_name, is_synthetic, meta = get_dataset_provenance()
    st.sidebar.markdown("**Data Provenance**")
    if is_synthetic:
        st.sidebar.warning(f"⚠️ **{source_name}**")
        st.sidebar.caption(
            "Offline demonstration mode active. Results are generated from synthetic relay trajectories "
            "and do NOT reflect empirical Tor observations."
        )
    else:
        st.sidebar.success(f"✅ **{source_name}**")
        st.sidebar.caption("Genuine 2026 Tor CollecTor consensus archives.")

    st.sidebar.divider()

    # 3. Artifact Status
    status = check_artifact_status()
    st.sidebar.markdown("**Pipeline Status**")
    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.caption(f"6h Models: {'✅' if status['metrics_6h'] else '❌'}")
        st.caption(f"6h Circuit: {'✅' if status['simulation_6h'] else '❌'}")
    with col2:
        st.caption(f"24h Models: {'✅' if status['metrics_24h'] else '❌'}")
        st.caption(f"24h Circuit: {'✅' if status['simulation_24h'] else '❌'}")

    st.sidebar.divider()
    st.sidebar.caption("Computer Networks (CN) Case Study · IEEE Research Architecture")

    return horizon_choice
