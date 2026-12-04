"""Train and evaluate a traffic-volume prediction model.

Run from the project root:
    python -m src.train_traffic_model
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "processed" / "traffic_cleaned.csv"
RAW_PATH = ROOT / "data" / "raw" / "traffic_data.csv"
MODEL_DIR = ROOT / "models"

NUMERIC_FEATURES = [
    "hour", "day_of_week", "month", "is_weekend",
    "temp", "rain_1h", "snow_1h", "clouds_all",
]
CATEGORICAL_FEATURES = ["weather_main", "holiday"]
TARGET = "traffic_volume"


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    if "date_time" not in data.columns:
        raise ValueError("The dataset must contain a 'date_time' column.")
    data["date_time"] = pd.to_datetime(data["date_time"], errors="coerce")
    data = data.dropna(subset=["date_time", TARGET]).copy()
    data["hour"] = data["date_time"].dt.hour
    data["day_of_week"] = data["date_time"].dt.dayofweek
    data["month"] = data["date_time"].dt.month
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    for column in ["temp", "rain_1h", "snow_1h", "clouds_all"]:
        if column not in data.columns:
            data[column] = np.nan
        data[column] = pd.to_numeric(data[column], errors="coerce")

    for column in CATEGORICAL_FEATURES:
        if column not in data.columns:
            data[column] = "Unknown"
        data[column] = data[column].fillna("Unknown").astype(str)

    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    return data.dropna(subset=[TARGET]).sort_values("date_time")


def main() -> None:
    source = CLEAN_PATH if CLEAN_PATH.exists() else RAW_PATH
    if not source.exists():
        raise FileNotFoundError(
            "Traffic data was not found. Run: python -m src.download_traffic"
        )

    print(f"Loading data from {source}")
    frame = prepare_features(pd.read_csv(source))
    if len(frame) < 100:
        raise ValueError("At least 100 valid traffic records are required.")

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    split_at = int(len(frame) * 0.8)
    train_data = frame.iloc[:split_at]
    test_data = frame.iloc[split_at:]
    X_train, y_train = train_data[feature_columns], train_data[TARGET]
    X_test, y_test = test_data[feature_columns], test_data[TARGET]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", RandomForestRegressor(
            n_estimators=120,
            max_depth=18,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    print("Training Random Forest model...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "model": "Random Forest Regressor",
        "target": TARGET,
        "train_rows": int(len(train_data)),
        "test_rows": int(len(test_data)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "test_period_start": str(test_data["date_time"].min()),
        "test_period_end": str(test_data["date_time"].max()),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "traffic_model.joblib")
    with (MODEL_DIR / "traffic_model_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\nModel evaluation (later 20% of the timeline):")
    for name, value in metrics.items():
        print(f"{name}: {value}")
    print(f"\nModel saved to: {MODEL_DIR / 'traffic_model.joblib'}")


if __name__ == "__main__":
    main()
