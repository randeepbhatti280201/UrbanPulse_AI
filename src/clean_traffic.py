"""Create a basic cleaned copy of the traffic dataset."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "raw" / "traffic_data.csv"
OUTPUT_DIR = ROOT / "data" / "processed"


def main() -> None:
    if not INPUT_PATH.exists():
        print("Dataset not found. First run: python -m src.download_traffic")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_PATH)
    rows_before = len(df)

    df = df.drop_duplicates().copy()
    if "date_time" in df.columns:
        df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")

    output_path = OUTPUT_DIR / "traffic_cleaned.csv"
    df.to_csv(output_path, index=False)

    print(f"Rows before duplicate removal: {rows_before:,}")
    print(f"Rows after duplicate removal: {len(df):,}")
    print(f"Cleaned data saved to: {output_path}")
    print("Review missing values before using this data for machine learning.")


if __name__ == "__main__":
    main()
