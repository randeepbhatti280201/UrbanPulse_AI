"""FastAPI service for location-based Ludhiana traffic predictions.

A Ludhiana-specific model must be trained and saved at
models/ludhiana_traffic_model.joblib before prediction requests can succeed.
The existing Minnesota model is intentionally not used here.
"""
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ludhiana_traffic_model.joblib"

# Initial selectable corridors. Expand this list as local data is collected.
LOCATIONS = [
    {"id": "ferozepur_road", "name": "Ferozepur Road", "area": "South-west Ludhiana"},
    {"id": "gt_road", "name": "GT Road", "area": "Central / east Ludhiana"},
    {"id": "pakhowal_road", "name": "Pakhowal Road", "area": "South Ludhiana"},
    {"id": "chandigarh_road", "name": "Chandigarh Road", "area": "East Ludhiana"},
    {"id": "jalandhar_bypass", "name": "Jalandhar Bypass", "area": "North Ludhiana"},
    {"id": "gill_road", "name": "Gill Road", "area": "South Ludhiana"},
    {"id": "dugri_road", "name": "Dugri Road", "area": "South Ludhiana"},
]

app = FastAPI(
    title="UrbanPulse AI - Ludhiana Traffic API",
    description="Location-based traffic forecasting API. Predictions require a Ludhiana-trained model.",
    version="1.0.0",
)


class TrafficPredictionRequest(BaseModel):
    location_id: str = Field(..., description="One of the IDs returned by /traffic/locations")
    prediction_time: datetime
    temperature_c: float = Field(25, ge=-10, le=60)
    rain_1h_mm: float = Field(0, ge=0, le=500)
    weather: str = Field("Clear", min_length=1, max_length=40)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "UrbanPulse AI Ludhiana Traffic API",
        "ludhiana_model_ready": MODEL_PATH.exists(),
    }


@app.get("/traffic/locations")
def get_locations():
    return {"city": "Ludhiana", "locations": LOCATIONS}


@app.post("/traffic/predict")
def predict_traffic(payload: TrafficPredictionRequest):
    location = next((item for item in LOCATIONS if item["id"] == payload.location_id), None)
    if location is None:
        raise HTTPException(status_code=404, detail="Unknown road. Fetch available roads from /traffic/locations.")

    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                "Ludhiana prediction model is not trained yet. Collect road-level Ludhiana traffic data, "
                "train a location-aware model, and save it as models/ludhiana_traffic_model.joblib. "
                "The Minnesota model is not suitable for this prediction."
            ),
        )

    timestamp = payload.prediction_time
    features = pd.DataFrame([{
        "location_id": payload.location_id,
        "hour": timestamp.hour,
        "day_of_week": timestamp.weekday(),
        "month": timestamp.month,
        "is_weekend": int(timestamp.weekday() >= 5),
        "temperature_c": payload.temperature_c,
        "rain_1h_mm": payload.rain_1h_mm,
        "weather": payload.weather,
    }])

    try:
        model = joblib.load(MODEL_PATH)
        predicted = max(0.0, float(model.predict(features)[0]))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not run the Ludhiana model. Check that its training features match the API contract: {exc}",
        ) from exc

    # Congestion thresholds must be calibrated per road using local observations.
    return {
        "city": "Ludhiana",
        "location": location,
        "prediction_time": timestamp.isoformat(),
        "predicted_vehicles_per_hour": round(predicted, 1),
        "congestion_level": None,
        "congestion_note": "Not calibrated yet: road-specific speed/volume thresholds require local observations.",
        "data_status": "model_prediction",
    }
