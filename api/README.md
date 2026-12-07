# Ludhiana location-based traffic API

## Run locally

From the repository root:

```bash
py -m pip install -r requirements.txt
py -m uvicorn api.main:app --reload
```

Open the interactive API documentation at http://127.0.0.1:8000/docs.

## Endpoints

- `GET /health` - service and model readiness
- `GET /traffic/locations` - selectable initial Ludhiana road corridors
- `POST /traffic/predict` - location-based prediction

## Important model requirement

Predictions are intentionally disabled until a Ludhiana-specific model is trained and saved as `models/ludhiana_traffic_model.joblib`. The model must be trained with the following input columns:

- `location_id`
- `hour`
- `day_of_week`
- `month`
- `is_weekend`
- `temperature_c`
- `rain_1h_mm`
- `weather`

The existing I-94 Minnesota model must not be used for Ludhiana roads. Congestion categories also need road-specific calibration from observed local traffic.
