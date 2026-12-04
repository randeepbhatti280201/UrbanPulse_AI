"""Interactive Streamlit dashboard for UrbanPulse AI."""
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
)

st.title("🏙️ UrbanPulse AI")
st.subheader("Smart City Intelligence Dashboard")
st.write(
    "Explore historical traffic patterns, identify high-volume periods, "
    "and estimate traffic volume with a machine-learning model."
)
st.info(
    "Data note: this project currently uses historical public traffic data. "
    "It is a learning prototype, not a live traffic-monitoring service or "
    "a measurement of current traffic in Ludhiana."
)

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
        data["traffic_volume"] = pd.to_numeric(
            data["traffic_volume"], errors="coerce"
        )
        data = data.dropna(subset=["traffic_volume"])
    return data


df = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
if df.empty or "traffic_volume" not in df.columns:
    st.error("The file does not contain usable traffic_volume records.")
    st.stop()

st.caption(
    f"Source: UCI Metro Interstate Traffic Volume | "
    f"File: {DATA_PATH.relative_to(ROOT)} | Historical observations"
)

with st.sidebar:
    st.header("Dashboard filters")
    filtered = df.copy()

    if "date" in filtered.columns:
        min_date = filtered["date"].min()
        max_date = filtered["date"].max()
        selected_dates = st.date_input(
            "Choose date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
            start_date, end_date = selected_dates
            filtered = filtered[
                filtered["date"].between(start_date, end_date)
            ]

    if "weather_main" in filtered.columns:
        weather_values = sorted(
            filtered["weather_main"].dropna().astype(str).unique().tolist()
        )
        selected_weather = st.multiselect(
            "Weather condition",
            options=weather_values,
            default=weather_values,
        )
        if selected_weather:
            filtered = filtered[
                filtered["weather_main"].astype(str).isin(selected_weather)
            ]

if filtered.empty:
    st.warning("No records match these filters. Change the filters in the sidebar.")
    st.stop()

st.markdown("### City traffic overview")
record_count = len(filtered)
average_traffic = filtered["traffic_volume"].mean()
peak_traffic = filtered["traffic_volume"].max()
high_threshold = df["traffic_volume"].quantile(0.90)
high_traffic_count = int((filtered["traffic_volume"] >= high_threshold).sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Filtered records", f"{record_count:,}")
m2.metric("Average traffic volume", f"{average_traffic:,.0f}")
m3.metric("Peak traffic volume", f"{peak_traffic:,.0f}")
m4.metric("High-traffic records", f"{high_traffic_count:,}")

st.caption(
    f"High traffic is defined here as at or above the dataset's historical "
    f"90th-percentile threshold ({high_threshold:,.0f}). It is an analytical "
    "flag, not a live congestion alert."
)

left, right = st.columns(2)
with left:
    st.markdown("### Traffic by hour")
    if "hour" in filtered.columns:
        hourly = filtered.groupby("hour")["traffic_volume"].mean()
        st.line_chart(hourly)
    else:
        st.info("No date_time column is available for hourly analysis.")

with right:
    st.markdown("### Traffic distribution")
    bins = pd.cut(filtered["traffic_volume"], bins=10)
    distribution = bins.value_counts().sort_index()
    distribution.index = distribution.index.astype(str)
    st.bar_chart(distribution)

if "date" in filtered.columns:
    st.markdown("### Daily traffic trend")
    daily = filtered.groupby("date")["traffic_volume"].mean()
    st.line_chart(daily)

if "weather_main" in filtered.columns:
    st.markdown("### Average traffic by weather")
    weather_chart = (
        filtered.groupby("weather_main")["traffic_volume"]
        .mean()
        .sort_values(ascending=False)
    )
    st.bar_chart(weather_chart)

st.markdown("### Highest traffic observations")
display_columns = [
    column for column in
    ["date_time", "traffic_volume", "weather_main", "temp", "rain_1h", "clouds_all"]
    if column in filtered.columns
]
top_rows = filtered.nlargest(10, "traffic_volume")[display_columns]
st.dataframe(top_rows, use_container_width=True)

st.download_button(
    "⬇️ Download filtered data as CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="urbanpulse_filtered_traffic.csv",
    mime="text/csv",
)

st.markdown("### Machine-learning model")
if MODEL_PATH.exists() and METRICS_PATH.exists():
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        model_metrics = json.load(file)
    st.success("A trained traffic prediction model is available.")
    a, b, c = st.columns(3)
    a.metric("Mean absolute error (MAE)", f"{model_metrics['mae']:,.1f}")
    b.metric("Root mean squared error (RMSE)", f"{model_metrics['rmse']:,.1f}")
    b.caption("Lower error values are generally better.")
    c.metric("R² score", f"{model_metrics['r2']:.3f}")
    st.caption(
        f"Model: {model_metrics['model']} | "
        f"Training records: {model_metrics['train_rows']:,} | "
        f"Test records: {model_metrics['test_rows']:,}"
    )

    @st.cache_resource
    def load_model(path: str):
        return joblib.load(path)

    model = load_model(str(MODEL_PATH))
    st.markdown("#### Try a traffic-volume estimate")
    st.caption(
        "Change the inputs to estimate traffic volume. This is a model estimate, "
        "not a live traffic count."
    )

    sample = filtered.iloc[0]
    sample_time = sample.get("date_time", pd.Timestamp.now())
    if pd.isna(sample_time):
        sample_time = pd.Timestamp.now()

    with st.form("traffic_prediction_form"):
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            hour = st.slider("Hour of day", 0, 23, int(sample_time.hour))
            day_of_week = st.selectbox(
                "Day of week",
                options=list(range(7)),
                index=int(sample_time.dayofweek),
                format_func=lambda value: [
                    "Monday", "Tuesday", "Wednesday", "Thursday",
                    "Friday", "Saturday", "Sunday"
                ][value],
            )
        with p2:
            month = st.slider("Month", 1, 12, int(sample_time.month))
            is_weekend = st.selectbox(
                "Weekend?", options=[0, 1],
                format_func=lambda value: "Yes" if value else "No",
            )
        with p3:
            temp = st.number_input(
                "Temperature (Kelvin)", value=float(sample.get("temp", 288.0))
            )
            rain = st.number_input(
                "Rain (mm)", min_value=0.0,
                value=float(sample.get("rain_1h", 0.0))
            )
        with p4:
            snow = st.number_input(
                "Snow (mm)", min_value=0.0,
                value=float(sample.get("snow_1h", 0.0))
            )
            clouds = st.slider(
                "Cloud cover (%)", 0, 100,
                int(max(0, min(100, sample.get("clouds_all", 0))))
            )

        weather_options = sorted(
            df.get("weather_main", pd.Series(["Clear"])).dropna().astype(str).unique()
        )
        holiday_options = sorted(
            df.get("holiday", pd.Series(["Unknown"])).fillna("Unknown").astype(str).unique()
        )
        q1, q2 = st.columns(2)
        with q1:
            weather = st.selectbox("Weather", weather_options)
        with q2:
            holiday = st.selectbox("Holiday", holiday_options)
        submitted = st.form_submit_button("Predict traffic volume")

    if submitted:
        input_row = pd.DataFrame([{
            "hour": hour,
            "day_of_week": day_of_week,
            "month": month,
            "is_weekend": is_weekend,
            "temp": temp,
            "rain_1h": rain,
            "snow_1h": snow,
            "clouds_all": clouds,
            "weather_main": weather,
            "holiday": holiday,
        }])
        estimate = max(0.0, float(model.predict(input_row)[0]))
        st.metric("Estimated traffic volume", f"{estimate:,.0f}")
else:
    st.warning("The prediction model has not been trained on this computer yet.")
    st.code("python -m src.train_traffic_model", language="bash")

st.markdown("### Project scope")
st.write(
    "- Traffic analysis and prediction are available when the dataset and model are ready.\n"
    "- Air-quality, waste, water, and energy modules are planned extensions.\n"
    "- Historical datasets from different locations must be analyzed separately."
)
st.caption("UrbanPulse AI | Educational smart-city analytics prototype")
