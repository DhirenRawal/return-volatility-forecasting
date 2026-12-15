from pathlib import Path

from forecast_study.evaluation import run_evaluation

if __name__ == "__main__":
    run_evaluation(Path(__file__).resolve().parent)
