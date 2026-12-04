"""Compare regression models using a chronological train/test split."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "traffic_cleaned.csv"
RAW = ROOT / "data" / "raw" / "traffic_data.csv"
OUT = ROOT / "models" / "model_comparison.csv"
NUMERIC = ["hour", "day_of_week", "month", "is_weekend", "temp", "rain_1h", "snow_1h", "clouds_all"]
CATEGORICAL = ["weather_main", "holiday"]
TARGET = "traffic_volume"


def prepare(frame):
    frame = frame.copy()
    frame["date_time"] = pd.to_datetime(frame["date_time"], errors="coerce")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    frame = frame.dropna(subset=["date_time", TARGET]).sort_values("date_time")
    frame["hour"] = frame["date_time"].dt.hour
    frame["day_of_week"] = frame["date_time"].dt.dayofweek
    frame["month"] = frame["date_time"].dt.month
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)
    for col in ["temp", "rain_1h", "snow_1h", "clouds_all"]:
        frame[col] = pd.to_numeric(frame.get(col), errors="coerce")
    for col in CATEGORICAL:
        frame[col] = frame.get(col, pd.Series("Unknown", index=frame.index)).fillna("Unknown").astype(str)
    return frame


def make_pipeline(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUMERIC),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def main():
    source = CLEAN if CLEAN.exists() else RAW
    if not source.exists():
        raise FileNotFoundError("Traffic data missing. Run python -m src.download_traffic first.")
    frame = prepare(pd.read_csv(source))
    if len(frame) < 100:
        raise ValueError("At least 100 valid rows are required.")
    split = int(len(frame) * 0.8)
    train, test = frame.iloc[:split], frame.iloc[split:]
    X_train, y_train = train[NUMERIC + CATEGORICAL], train[TARGET]
    X_test, y_test = test[NUMERIC + CATEGORICAL], test[TARGET]
    candidates = [
        ("Linear Regression", LinearRegression()),
        ("Decision Tree", DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=42)),
        ("Random Forest", RandomForestRegressor(n_estimators=60, max_depth=18, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    ]
    results = []
    for name, estimator in candidates:
        print(f"Training {name}...")
        pipeline = make_pipeline(estimator)
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        results.append({
            "model": name,
            "mae": mean_absolute_error(y_test, pred),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "r2": r2_score(y_test, pred),
            "train_rows": len(train),
            "test_rows": len(test),
        })
    result = pd.DataFrame(results).sort_values("rmse")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT, index=False)
    print("\nModel comparison (lower MAE/RMSE and generally higher R2 are preferable):")
    print(result.to_string(index=False))
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
