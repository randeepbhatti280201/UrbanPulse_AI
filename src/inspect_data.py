"""Inspect the downloaded traffic dataset."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "traffic_data.csv"


def main() -> None:
    if not DATA_PATH.exists():
        print("Dataset not found. First run: python -m src.download_traffic")
        return

    df = pd.read_csv(DATA_PATH)
    print("\n--- First five rows ---")
    print(df.head())
    print("\n--- Dataset information ---")
    df.info()
    print("\n--- Missing values per column ---")
    print(df.isna().sum())
    print("\n--- Duplicate rows ---")
    print(df.duplicated().sum())
    print("\n--- Summary statistics ---")
    print(df.describe(include="all"))


if __name__ == "__main__":
    main()
