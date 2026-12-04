"""Starter Streamlit dashboard for UrbanPulse AI."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "traffic_data.csv"

st.set_page_config(page_title="UrbanPulse AI", page_icon="🏙️", layout="wide")
st.title("🏙️ UrbanPulse AI")
st.subheader("Smart City Intelligence Dashboard")
st.write(
    "Explore historical urban data and build evidence-based insights "
    "for smarter, more sustainable city planning."
)

st.info(
    "Starter version: this dashboard uses historical public traffic data. "
    "It is not a live city-monitoring system."
)

if not DATA_PATH.exists():
    st.warning("Traffic dataset has not been downloaded yet.")
    st.code("python -m src.download_traffic", language="bash")
    st.stop()

df = pd.read_csv(DATA_PATH)

st.caption("Dataset: UCI Metro Interstate Traffic Volume (historical data)")
metric1, metric2 = st.columns(2)
metric1.metric("Records", f"{len(df):,}")
metric2.metric("Data columns", len(df.columns))

st.markdown("### Dataset preview")
st.dataframe(df.head(20), use_container_width=True)

if "traffic_volume" in df.columns:
    st.markdown("### Traffic volume distribution")
    st.bar_chart(df["traffic_volume"].value_counts().sort_index())

st.markdown("### Planned modules")
st.write("- Air quality analysis")
st.write("- Traffic prediction")
st.write("- Waste, water, and energy analysis (future extensions)")
