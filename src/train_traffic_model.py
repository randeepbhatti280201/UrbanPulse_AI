"""Train the UrbanPulse Ludhiana demonstration model.

The four original survey rows are kept in their source file. A separate
synthetic_demo CSV is included for pipeline demonstration only. Because the
training set includes simulated records, this script does NOT calculate or
claim model accuracy.
Run from project root: py -m src.train_traffic_model
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
OBSERVED_PATH = ROOT / "data" / "surveys" / "ludhiana_traffic_survey.csv"
SYNTHETIC_PATH = ROOT / "data" / "surveys" / "ludhiana_traffic_synthetic_demo.csv"
MODEL_DIR = ROOT / "models"
VEHICLE_COLUMNS = ["two_wheelers", "cars", "buses", "trucks", "autos", "other_vehicles"]
NUMERIC_FEATURES = ["hour", "day_of_week", "month", "is_weekend"]
CATEGORICAL_FEATURES = ["location", "weather"]
TARGET = "vehicles_per_hour"

def load_rows(path, source_label):
    frame = pd.read_csv(path)
    required = ["date", "start_time", "end_time", "location", "weather", *VEHICLE_COLUMNS]
    missing = [c for c in required if c not in frame.columns]
    if missing: raise ValueError(f"{path.name} missing columns: {', '.join(missing)}")
    start = pd.to_datetime(frame["date"].astype(str) + " " + frame["start_time"].astype(str), errors="coerce")
    end = pd.to_datetime(frame["date"].astype(str) + " " + frame["end_time"].astype(str), errors="coerce")
    duration = (end - start).dt.total_seconds() / 3600
    counts = frame[VEHICLE_COLUMNS].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=len(VEHICLE_COLUMNS))
    frame = frame.copy()
    frame["vehicles_per_hour"] = counts / duration
    frame["date_time"] = start
    frame["data_source"] = source_label
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["date_time", "vehicles_per_hour"])
    frame = frame[frame["vehicles_per_hour"] >= 0].copy()
    frame["hour"] = frame["date_time"].dt.hour
    frame["day_of_week"] = frame["date_time"].dt.dayofweek
    frame["month"] = frame["date_time"].dt.month
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)
    frame["location"] = frame["location"].fillna("Unknown").astype(str)
    frame["weather"] = frame["weather"].fillna("Unknown").astype(str)
    return frame

def build_model():
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocessing", prep), ("regressor", DecisionTreeRegressor(max_depth=5, min_samples_leaf=2, random_state=42))])

def main():
    if not OBSERVED_PATH.exists() or not SYNTHETIC_PATH.exists():
        raise FileNotFoundError("Both observed and synthetic Ludhiana survey CSV files must be present.")
    observed = load_rows(OBSERVED_PATH, "observed_sample_4_rows")
    synthetic = load_rows(SYNTHETIC_PATH, "simulated_demo_50_rows")
    data = pd.concat([observed, synthetic], ignore_index=True).sort_values("date_time")
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET]
    model = build_model(); model.fit(X, y)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "ludhiana_traffic_model.joblib"
    metrics_path = MODEL_DIR / "traffic_model_metrics.json"
    joblib.dump(model, model_path)
    metrics = {
        "model": "Decision Tree Regressor", "city": "Ludhiana", "target": TARGET,
        "target_description": "Hourly rate scaled from 15-minute survey interval vehicle counts",
        "observed_rows": int(len(observed)), "simulated_rows": int(len(synthetic)),
        "training_rows_total": int(len(data)),
        "evaluation_status": "not_evaluated_simulated_data_included",
        "mae": None, "rmse": None, "r2": None,
        "warning": "50 rows are simulated demonstration records, not real observations. No accuracy claim is made. Predictions are experimental only.",
        "source_files": ["data/surveys/ludhiana_traffic_survey.csv", "data/surveys/ludhiana_traffic_synthetic_demo.csv"]
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Observed rows: {len(observed)}; simulated demo rows: {len(synthetic)}; total used: {len(data)}")
    print("Accuracy metrics intentionally not calculated because simulated data is included.")
    print(f"Model saved: {model_path}"); print(f"Metrics saved: {metrics_path}")

if __name__ == "__main__": main()
