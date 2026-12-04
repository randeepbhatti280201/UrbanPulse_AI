# UrbanPulse AI – Smart City Intelligence

A beginner-friendly AI/ML project that explores urban challenges using public datasets.
The first version focuses on **traffic volume** and **air quality**. Later modules can
extend to waste, water, and energy when suitable public datasets are added.

## Project goals
- Explore historical city data.
- Clean and analyze traffic and air-quality measurements.
- Visualize patterns and trends.
- Build and evaluate prediction models.
- Present results in an interactive Streamlit dashboard.

## Important data note
The starter project uses historical public datasets from different locations and years.
They are not live measurements and should not be presented as current data for Ludhiana
or any other city.

## Folder guide
- `data/raw/`: downloaded original datasets (kept out of version control).
- `data/processed/`: cleaned datasets.
- `notebooks/`: optional Jupyter notebooks for exploration.
- `src/`: reusable Python code.
- `models/`: saved trained models.
- `reports/figures/`: charts and visual outputs.
- `app/`: Streamlit dashboard.

## Setup in VS Code (Windows)
1. Install Python 3.10 or newer and the Python extension in VS Code.
2. Open this folder in VS Code.
3. Open **Terminal → New Terminal**.
4. Create a virtual environment:
   ```powershell
   py -m venv .venv
   ```
5. Activate it:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, run this once in the same terminal:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .venv\Scripts\Activate.ps1
   ```
6. Install packages:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Download the starter traffic dataset
Run:
```powershell
python -m src.download_traffic
```
The script downloads the UCI Metro Interstate Traffic Volume dataset and saves it
to `data/raw/traffic_data.csv`.

## Launch the dashboard
After downloading the traffic dataset:
```powershell
streamlit run app/dashboard.py
```

## Suggested development order
1. Download and inspect the traffic dataset.
2. Clean the data and perform exploratory data analysis (EDA).
3. Add the air-quality dataset and analyze it separately.
4. Build prediction models and evaluate them.
5. Expand the dashboard and add more urban modules.
