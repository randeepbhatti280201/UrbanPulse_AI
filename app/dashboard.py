"""Modern Streamlit dashboard for UrbanPulse AI."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "processed" / "traffic_cleaned.csv"
RAW_PATH = ROOT / "data" / "raw" / "traffic_data.csv"
MODEL_PATH = ROOT / "models" / "traffic_model.joblib"
METRICS_PATH = ROOT / "models" / "traffic_model_metrics.json"

st.set_page_config(
    page_title="UrbanPulse AI | Smart City Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#e8f1f8; --muted:#9bb0c3; --teal:#36d6c3; --blue:#62a8ff; }
.stApp {
  background: radial-gradient(ellipse at 12% 0%, rgba(28,104,128,.25), transparent 35%),
              radial-gradient(ellipse at 90% 10%, rgba(46,87,155,.22), transparent 30%),
              #071522;
  color:var(--ink); font-family:'DM Sans',sans-serif;
}
[data-testid="stHeader"] { background:rgba(7,21,34,.75); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0d2435,#0a1a29); border-right:1px solid rgba(125,177,205,.15); }
[data-testid="stSidebar"] * { color:#dceaf4; }
.block-container { padding-top:2rem; padding-bottom:3rem; max-width:1440px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif; color:#f2f8fc; letter-spacing:-.4px; }
h1 { font-size:2.6rem !important; font-weight:700 !important; }
p, label, .stCaption { color:#b5c7d6; }
.hero {
  padding:1.65rem 1.8rem; border:1px solid rgba(91,190,204,.25);
  border-radius:22px; margin-bottom:1.2rem;
  background:linear-gradient(115deg,rgba(17,63,78,.92),rgba(17,40,66,.9));
  box-shadow:0 18px 50px rgba(0,0,0,.18);
}
.eyebrow { color:#5ce0cf; text-transform:uppercase; font-size:.72rem; font-weight:800; letter-spacing:2px; }
.hero-title { font-family:'Space Grotesk',sans-serif; color:#f5fbff; font-size:2.25rem; font-weight:700; margin:.3rem 0; }
.hero-copy { color:#b9d0df; font-size:1rem; max-width:780px; }
.kpi {
  background:linear-gradient(145deg,rgba(19,47,66,.98),rgba(12,32,49,.98));
  border:1px solid rgba(112,171,195,.2); border-radius:17px;
  padding:1rem 1.15rem; min-height:125px;
  box-shadow:0 10px 28px rgba(0,0,0,.13);
}
.kpi-label { color:#9fb9ca; font-size:.8rem; font-weight:600; }
.kpi-value { color:#f2fbff; font-family:'Space Grotesk',sans-serif; font-size:1.8rem; font-weight:700; margin-top:.45rem; }
.kpi-icon { font-size:1.2rem; margin-right:.35rem; }
.section-head { margin:1.7rem 0 .7rem; padding-bottom:.5rem; border-bottom:1px solid rgba(123,177,199,.18); }
.panel {
  background:rgba(14,35,52,.72); border:1px solid rgba(112,171,195,.18);
  border-radius:17px; padding:1rem 1.1rem;
}
div[data-testid="stMetric"] { background:rgba(14,35,52,.75); border:1px solid rgba(112,171,195,.18); padding:14px 16px; border-radius:15px; }
.stButton>button, .stDownloadButton>button, .stFormSubmitButton>button {
  background:linear-gradient(100deg,#19a99d,#277dc5); color:white; border:0;
  border-radius:10px; font-weight:700; padding:.55rem 1rem;
}
.stButton>button:hover, .stDownloadButton>button:hover, .stFormSubmitButton>button:hover {
  border:0; color:white; filter:brightness(1.12);
}
div[data-baseweb="select"] > div, .stDateInput input, .stNumberInput input {
  background:#102b40; border-color:#31536b; color:#edf7ff;
}
[data-testid="stDataFrame"] { border:1px solid rgba(112,171,195,.2); border-radius:12px; overflow:hidden; }
div[data-testid="stAlert"] { border-radius:12px; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">UrbanPulse AI · Smart City Analytics</div>
  <div class="hero-title">See the city. Understand the flow.</div>
  <div class="hero-copy">Explore historical traffic patterns, discover peak periods and use machine learning to estimate traffic volume.</div>
</div>
""", unsafe_allow_html=True)

DATA_PATH = CLEAN_PATH if CLEAN_PATH.exists() else RAW_PATH
if not DATA_PATH.exists():
    st.warning("Traffic dataset has not been downloaded yet.")
    st.code("python -m src.download_traffic", language="bash")
    st.stop()


@st.cache_data
def load_data(path: str, modified: float) -> pd.DataFrame:
    data = pd.read_csv(path)
    if "date_time" in data.columns:
        data["date_time"] = pd.to_datetime(data["date_time"], errors="coerce")
        data = data.dropna(subset=["date_time"])
        data["hour"] = data["date_time"].dt.hour
        data["day_name"] = data["date_time"].dt.day_name()
        data["date"] = data["date_time"].dt.date
    if "traffic_volume" in data.columns:
        data["traffic_volume"] = pd.to_numeric(data["traffic_volume"], errors="coerce")
        data = data.dropna(subset=["traffic_volume"])
    return data


df = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
if df.empty or "traffic_volume" not in df.columns:
    st.error("The file does not contain usable traffic_volume records.")
    st.stop()

with st.sidebar:
    st.markdown("## 🎛️ Control room")
    st.caption("Refine the historical traffic view")
    filtered = df.copy()
    if "date" in filtered.columns:
        min_date, max_date = filtered["date"].min(), filtered["date"].max()
        selected_dates = st.date_input(
            "Observation period", value=(min_date, max_date),
            min_value=min_date, max_value=max_date,
        )
        if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
            filtered = filtered[filtered["date"].between(*selected_dates)]
    if "weather_main" in filtered.columns:
        weather_values = sorted(filtered["weather_main"].dropna().astype(str).unique().tolist())
        selected_weather = st.multiselect("Weather conditions", weather_values, default=weather_values)
        if selected_weather:
            filtered = filtered[filtered["weather_main"].astype(str).isin(selected_weather)]
    st.divider()
    st.caption("DATA SOURCE")
    st.markdown("**UCI Metro Interstate Traffic Volume**")
    st.caption("Historical observations · 2012–2018")

if filtered.empty:
    st.warning("No records match these filters. Adjust the controls in the sidebar.")
    st.stop()

st.markdown('<div class="section-head"><span class="eyebrow">01 / Overview</span><h2>Traffic at a glance</h2></div>', unsafe_allow_html=True)
record_count = len(filtered)
average_traffic = filtered["traffic_volume"].mean()
peak_traffic = filtered["traffic_volume"].max()
high_threshold = df["traffic_volume"].quantile(0.90)
high_traffic_count = int((filtered["traffic_volume"] >= high_threshold).sum())

metrics = [
    ("🗂️", "Records in view", f"{record_count:,}"),
    ("↗️", "Average traffic", f"{average_traffic:,.0f}"),
    ("🚦", "Peak traffic", f"{peak_traffic:,.0f}"),
    ("⚡", "High-traffic records", f"{high_traffic_count:,}"),
]
cols = st.columns(4)
for col, (icon, label, value) in zip(cols, metrics):
    with col:
        st.markdown(f'<div class="kpi"><div class="kpi-label"><span class="kpi-icon">{icon}</span>{label}</div><div class="kpi-value">{value}</div></div>', unsafe_allow_html=True)

st.caption(f"High traffic means at or above the historical 90th-percentile threshold ({high_threshold:,.0f}); it is an analytical flag, not a live congestion alert.")

st.markdown('<div class="section-head"><span class="eyebrow">02 / Patterns</span><h2>Discover traffic patterns</h2></div>', unsafe_allow_html=True)
left, right = st.columns(2)
with left:
    st.markdown("#### 🕒 Hourly traffic rhythm")
    if "hour" in filtered.columns:
        st.line_chart(filtered.groupby("hour")["traffic_volume"].mean(), color="#36d6c3")
    else:
        st.info("No date_time column is available for hourly analysis.")
with right:
    st.markdown("#### 📊 Traffic volume distribution")
    bins = pd.cut(filtered["traffic_volume"], bins=10)
    distribution = bins.value_counts().sort_index()
    distribution.index = distribution.index.astype(str)
    st.bar_chart(distribution, color="#62a8ff")

if "date" in filtered.columns:
    st.markdown("#### 📅 Daily traffic trend")
    st.line_chart(filtered.groupby("date")["traffic_volume"].mean(), color="#36d6c3")

if "weather_main" in filtered.columns:
    st.markdown("#### 🌦️ Traffic by weather")
    weather_chart = filtered.groupby("weather_main")["traffic_volume"].mean().sort_values(ascending=False)
    st.bar_chart(weather_chart, color="#62a8ff")

st.markdown('<div class="section-head"><span class="eyebrow">03 / Explore</span><h2>Peak traffic observations</h2></div>', unsafe_allow_html=True)
display_columns = [c for c in ["date_time", "traffic_volume", "weather_main", "temp", "rain_1h", "clouds_all"] if c in filtered.columns]
st.dataframe(filtered.nlargest(10, "traffic_volume")[display_columns], use_container_width=True, hide_index=True)
st.download_button("⬇️  Export filtered data (CSV)", data=filtered.to_csv(index=False).encode("utf-8"), file_name="urbanpulse_filtered_traffic.csv", mime="text/csv")

st.markdown('<div class="section-head"><span class="eyebrow">04 / Intelligence</span><h2>Machine-learning insights</h2></div>', unsafe_allow_html=True)
if MODEL_PATH.exists() and METRICS_PATH.exists():
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        model_metrics = json.load(file)
    st.success("Traffic prediction model is ready.")
    a, b, c = st.columns(3)
    a.metric("MAE · lower is better", f"{model_metrics['mae']:,.1f}")
    b.metric("RMSE · lower is better", f"{model_metrics['rmse']:,.1f}")
    c.metric("R² score", f"{model_metrics['r2']:.3f}")
    st.caption(f"{model_metrics['model']} · {model_metrics['train_rows']:,} training rows · {model_metrics['test_rows']:,} test rows")

    @st.cache_resource
    def load_model(path: str):
        return joblib.load(path)

    model = load_model(str(MODEL_PATH))
    st.markdown("#### Estimate traffic volume")
    st.caption("Adjust the conditions below to generate a model estimate. This is not a live traffic count.")
    sample = filtered.iloc[0]
    sample_time = sample.get("date_time", pd.Timestamp.now())
    if pd.isna(sample_time):
        sample_time = pd.Timestamp.now()

    with st.form("traffic_prediction_form"):
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            hour = st.slider("Hour of day", 0, 23, int(sample_time.hour))
            day_of_week = st.selectbox("Day of week", list(range(7)), index=int(sample_time.dayofweek),
                format_func=lambda v: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][v])
        with p2:
            month = st.slider("Month", 1, 12, int(sample_time.month))
            is_weekend = st.selectbox("Weekend?", [0, 1], format_func=lambda v: "Yes" if v else "No")
        with p3:
            temp = st.number_input("Temperature (Kelvin)", value=float(sample.get("temp", 288.0)))
            rain = st.number_input("Rain (mm)", min_value=0.0, value=float(sample.get("rain_1h", 0.0)))
        with p4:
            snow = st.number_input("Snow (mm)", min_value=0.0, value=float(sample.get("snow_1h", 0.0)))
            clouds = st.slider("Cloud cover (%)", 0, 100, int(max(0, min(100, sample.get("clouds_all", 0)))))
        weather_options = sorted(df.get("weather_main", pd.Series(["Clear"])).dropna().astype(str).unique())
        holiday_options = sorted(df.get("holiday", pd.Series(["Unknown"])).fillna("Unknown").astype(str).unique())
        q1, q2 = st.columns(2)
        with q1:
            weather = st.selectbox("Weather", weather_options)
        with q2:
            holiday = st.selectbox("Holiday", holiday_options)
        submitted = st.form_submit_button("✨  Predict traffic volume", use_container_width=True)

    if submitted:
        input_row = pd.DataFrame([{
            "hour": hour, "day_of_week": day_of_week, "month": month,
            "is_weekend": is_weekend, "temp": temp, "rain_1h": rain,
            "snow_1h": snow, "clouds_all": clouds,
            "weather_main": weather, "holiday": holiday,
        }])
        estimate = max(0.0, float(model.predict(input_row)[0]))
        st.metric("Estimated traffic volume", f"{estimate:,.0f}")
else:
    st.info("The prediction model has not been trained on this computer yet.")
    st.code("python -m src.train_traffic_model", language="bash")

st.markdown('<div class="section-head"><span class="eyebrow">05 / About</span><h2>Project scope</h2></div>', unsafe_allow_html=True)
st.markdown("""
<div class="panel">
  <b>Built for learning and exploration.</b><br><br>
  • Traffic analysis and prediction use historical public observations.<br>
  • Air quality, waste, water and energy modules are planned extensions.<br>
  • This prototype is not a live monitoring service and does not report current Ludhiana traffic.
</div>
""", unsafe_allow_html=True)
st.markdown("<br><div style='text-align:center;color:#7893a8;font-size:.8rem'>URBANPULSE AI · SMART CITY ANALYTICS PROTOTYPE</div>", unsafe_allow_html=True)
