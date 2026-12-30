
from pathlib import Path
import pandas as pd

# Project folder
ROOT = Path(__file__).resolve().parents[1]

# Input and output files
SOURCE = ROOT / "data" / "surveys" / "ludhiana_traffic_survey.csv"
OUTPUT = ROOT / "data" / "processed" / "ludhiana_traffic_clean.csv"

# Vehicle categories
vehicle_columns = [
    "two_wheelers",
    "cars",
    "buses",
    "trucks",
    "autos",
    "other_vehicles",
]

# Check input file
if not SOURCE.exists():
    raise SystemExit(f"Survey file not found: {SOURCE}")

# Read CSV
df = pd.read_csv(SOURCE)

required_columns = [
    "date",
    "start_time",
    "end_time",
    "location",
    "direction",
    *vehicle_columns,
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise SystemExit(f"Missing columns: {missing}")

# Remove empty survey rows
df = df.dropna(
    subset=["date", "start_time", "location"],
    how="all"
)

if df.empty:
    print("No traffic observations recorded yet.")
    print("Complete your survey CSV first.")
    raise SystemExit(0)

# Validate vehicle counts
for col in vehicle_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[vehicle_columns].isna().any().any():
    raise SystemExit(
        "Invalid vehicle counts. Enter numbers, "
        "and use 0 when no vehicles were counted."
    )

if (df[vehicle_columns] < 0).any().any():
    raise SystemExit("Vehicle counts cannot be negative.")

# Calculate total vehicles
df["total_vehicles"] = df[vehicle_columns].sum(axis=1)

# Validate dates
df["date"] = pd.to_datetime(
    df["date"], errors="coerce"
).dt.strftime("%Y-%m-%d")

if df["date"].isna().any():
    raise SystemExit("Please correct invalid dates.")

# Save processed dataset
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("Ludhiana traffic data processed successfully!")
print("Total observations:", len(df))
print("Output file:", OUTPUT)
