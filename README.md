# UrbanPulse AI – Smart City Intelligence

A beginner-friendly AI/ML project that explores urban challenges using public datasets. The current implemented module focuses on **historical traffic volume** from the UCI Metro Interstate Traffic Volume dataset.

## Current features

- Download, inspect and clean the historical traffic dataset.
- Interactive dark-themed Streamlit dashboard.
- Date, weather and weekday filters.
- KPI cards for records, average traffic, peak traffic, busiest hour and busiest day.
- Hourly traffic rhythm and traffic-volume distribution.
- Day-of-week versus hour heatmap.
- Weekday versus weekend comparison.
- Weather and rainfall impact exploration.
- Daily traffic trend and peak-observation table.
- Export filtered records as CSV.
- Fast Decision Tree traffic prediction and evaluation (Decision Tree removed to avoid long training times).
- Compare Linear Regression and Decision Tree models.
- Generate and download a PDF traffic analysis report.

## Important data note

The UCI Metro Interstate Traffic Volume dataset contains historical observations from Interstate 94 in Minnesota, USA, from 2012–2018. It is not live traffic and does not represent current traffic in Ludhiana or any other city. Model predictions are estimates based on historical patterns, not official traffic counts.

Air quality, waste, water and energy are future modules. They need their own reliable, documented datasets and should not be combined as if they were measurements from the same city or period.

## Folder guide

- `data/raw/`: original downloaded datasets (kept out of version control).
- `data/processed/`: cleaned datasets.
- `src/`: reusable data, training, comparison and reporting scripts.
- `models/`: locally generated model and metrics.
- `reports/`: generated PDF report.
- `app/`: Streamlit dashboard.

## Setup in VS Code (Windows CMD)

Run commands from the project root:

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If your existing virtual environment is already activated, do not create another one.

## Run the project

### 1. Download data (if not already present)

```cmd
python -m src.download_traffic
```

### 2. Inspect and clean data

```cmd
python -m src.inspect_data
python -m src.clean_traffic
```

### 3. Train the fast Decision Tree model

```cmd
python -m src.train_traffic_model
```

### 4. Compare machine-learning algorithms

```cmd
python -m src.compare_models
```

The comparison evaluates Linear Regression, Decision Tree and Random Forest using a time-ordered 80/20 split. Results are saved to `models/model_comparison.csv`.

### 5. Generate a PDF report

```cmd
python -m src.generate_report
```

The report is saved to `reports/traffic_report.pdf`.

### 6. Launch the dashboard

```cmd
python -m streamlit run app/dashboard.py
```

Open the local URL shown by Streamlit, usually `http://localhost:8501`.

## Model metrics

- MAE: average absolute prediction error; lower is better.
- RMSE: penalizes larger errors more strongly; lower is better.
- R²: proportion of target variation explained by the model; closer to 1 is generally better.

## Future development

Add air quality, waste, water and energy only after obtaining appropriate public datasets. Clearly document each dataset's location, dates, units and limitations. Add live data only when a reliable API is available.
