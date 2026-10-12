"""Page 2: Relay Analysis & Historical Trajectory Explorer."""

from pathlib import Path
import streamlit as st
import pandas as pd

from dashboard.components.sidebar import render_sidebar
from dashboard.components.charts import plot_relay_timeseries

horizon = render_sidebar()

st.title("🔍 Relay Trajectory & Lifecycle Analysis")
st.caption("Inspect individual relay appearance histories, session continuity, and departure labels.")

# Load available timeline
data_paths = [
    Path("data/processed/relay_timeline.parquet"),
    Path("data/synthetic/synthetic_timeline.parquet"),
]

df = None
loaded_path = None
for p in data_paths:
    if p.exists():
        try:
            df = pd.read_parquet(p)
            loaded_path = p
            break
        except Exception:
            continue

if df is None:
    st.error("No relay timeline dataset found. Run `scripts/train_models.py` or synthetic data generator first.")
    st.stop()

# Select relay
relays = df[["fingerprint", "nickname"]].drop_duplicates().sort_values("nickname")
relay_options = {
    f"{row['nickname']} ({row['fingerprint'][:8]}...)": row["fingerprint"]
    for _, row in relays.iterrows()
}

selected_label = st.selectbox("Select Relay to Analyze:", options=list(relay_options.keys()))
selected_fp = relay_options[selected_label]

relay_df = df[df["fingerprint"] == selected_fp].sort_values("consensus_hour")

# Key Metrics for this Relay
st.divider()
c1, c2, c3, c4 = st.columns(4)

total_obs = len(relay_df)
avg_bw = float(relay_df["bandwidth"].mean()) if "bandwidth" in relay_df.columns else float(relay_df["bw"].mean())
first_seen = str(relay_df["consensus_hour"].min())
last_seen = str(relay_df["consensus_hour"].max())

c1.metric("Observations in Dataset", f"{total_obs:,} Hours")
c2.metric("Mean Bandwidth Weight", f"{avg_bw:,.0f} KB/s")
c3.metric("First Observed", first_seen[:16])
c4.metric("Last Observed", last_seen[:16])

# Flags assigned
st.markdown("#### Assigned Directory Flags")
latest_row = relay_df.iloc[-1]
flag_cols = ["flag_stable", "flag_guard", "flag_exit", "flag_fast", "flag_running", "flag_valid"]
flag_display = []
for fc in flag_cols:
    if fc in latest_row:
        is_set = bool(latest_row[fc])
        flag_display.append(f"**{fc.replace('flag_', '').title()}:** {'🟢 Yes' if is_set else '⚪ No'}")

st.markdown(" · ".join(flag_display))

# Bandwidth Trajectory Chart
st.divider()
st.markdown("#### Bandwidth Weight History")
fig = plot_relay_timeseries(relay_df, selected_fp)
st.plotly_chart(fig, use_container_width=True)

# Table of recent observations
with st.expander("Recent Consensus Snapshot Records", expanded=False):
    st.dataframe(relay_df.tail(20), hide_index=True, use_container_width=True)
