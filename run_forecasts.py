import argparse
from pathlib import Path

from forecast_study.workflow import run_forecasts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate validation, freeze specifications, then forecast the test sample."
    )
    parser.add_argument("--phase", choices=["all", "validation", "test"], default="all")
    args = parser.parse_args()
    run_forecasts(Path(__file__).resolve().parent, args.phase)
