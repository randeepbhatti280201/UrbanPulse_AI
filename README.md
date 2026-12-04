# UrbanPulse AI – Smart City Intelligence

A beginner-friendly AI/ML project that explores urban challenges using public datasets. The current working module focuses on **historical traffic volume**. Air quality is a planned separate module; waste, water, and energy can be added when suitable datasets are available.

## Current features

- Download the UCI Metro Interstate Traffic Volume dataset.
- Inspect missing values, duplicates, data types, and summary statistics.
- Create a cleaned traffic dataset.
- Explore traffic volume by hour, day, and weather condition.
- Filter the dashboard by date range and weather.
- View average, peak, and historically high-traffic observations.
- Download filtered dashboard data as CSV.
- Train a Random Forest traffic-volume prediction model.
- Evaluate the model with MAE, RMSE, and R².
- Enter sample weather and time conditions in the dashboard to estimate traffic volume.

## Important data note

The starter project uses historical public datasets from different locations and years. They are not live measurements and should not be presented as current data for Ludhiana or any other city. Model predictions are estimates based on historical patterns, not official traffic counts.

## Folder guide

- `data/raw/`: downloaded original datasets (kept out of version control).
- `data/processed/`: cleaned datasets.
- `notebooks/`: optional Jupyter notebooks for exploration.
- `src/`: reusable Python code and model training.
- `models/`: locally saved trained model and evaluation metrics (kept out of version control).
- `reports/figures/`: charts and visual outputs.
- `app/`: Streamlit dashboard.

## Setup in VS Code (Windows CMD)

1. Install Python 3.10 or newer and the Python extension in VS Code.
2. Open this project folder in VS Code.
3. Open **Terminal → New Terminal**.
4. Create a virtual environment:
   ```cmd
   py -m venv .venv
   ```
5. Activate it in Command Prompt:
   ```cmd
   .venv\Scripts\activate.bat
   ```
6. Install packages:
   ```cmd
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

## Run the project

Run these commands from the project root, one at a time:

### 1. Download traffic data

```cmd
python -m src.download_traffic
```

This downloads the UCI Metro Interstate Traffic Volume dataset and saves it to `data/raw/traffic_data.csv`. It needs an internet connection and may take a little time.

### 2. Inspect and clean the data

```cmd
python -m src.inspect_data
python -m src.clean_traffic
```

The cleaned file is saved to `data/processed/traffic_cleaned.csv`.

### 3. Train the traffic prediction model

```cmd
python -m src.train_traffic_model
```

The model is evaluated on the later 20% of the time-ordered observations. The model and metrics are saved locally in `models/`. They are not committed to GitHub because generated model files can be large and depend on the downloaded dataset.

### 4. Launch the dashboard

```cmd
python -m streamlit run app/dashboard.py
```

Open the local URL shown by Streamlit, usually `http://localhost:8501`.

## Suggested future development

1. Add and analyze the air-quality dataset separately.
2. Compare traffic and air-quality patterns only where dates and locations are compatible.
3. Add waste, water, and energy modules using documented public datasets.
4. Add location-specific or live data only when a reliable data source and API are available.
