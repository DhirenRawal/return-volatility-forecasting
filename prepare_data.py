import argparse
import json
from pathlib import Path

from forecast_study.data import download_snapshot, load_returns

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Validate the bundled snapshot or explicitly download a replacement."
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    config = json.loads((root / "config.json").read_text())
    if args.refresh or not (root / "data/prices.parquet").exists():
        download_snapshot(config, root / "data")
    data = load_returns(config, root / "data")
    print(
        data.groupby("ticker").agg(
            rows=("date", "size"), start=("date", "min"), end=("date", "max")
        )
    )
