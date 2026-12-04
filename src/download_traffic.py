"""Download the UCI Metro Interstate Traffic Volume dataset."""
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading the UCI traffic dataset (ID 492)...")

    dataset = fetch_ucirepo(id=492)
    features = dataset.data.features
    targets = dataset.data.targets
    df = pd.concat([features, targets], axis=1)

    output_path = RAW_DIR / "traffic_data.csv"
    df.to_csv(output_path, index=False)

    print(f"Saved {len(df):,} rows to: {output_path}")
    print("\nFirst five rows:")
    print(df.head())
    print("\nDataset shape:", df.shape)
    print("\nColumns:", ", ".join(df.columns.astype(str)))


if __name__ == "__main__":
    main()
