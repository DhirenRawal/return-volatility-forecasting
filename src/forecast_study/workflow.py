import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_returns, sha256
from .engine import forecast_asset
from .statistics import qlike


def forecast_source_hashes():
    directory = Path(__file__).parent
    return {
        name: sha256(directory / name)
        for name in ["data.py", "engine.py", "models.py", "workflow.py"]
    }


def select_models(validation):
    scores = []
    for family, candidates in [
        ("mean", ["ar_1", "ar_5"]),
        ("variance", ["garch_normal", "garch_t"]),
    ]:
        for priority, model in enumerate(candidates):
            sample = validation.loc[(validation.family == family) & (validation.model == model)]
            if sample.empty or sample.status.ne("ok").any():
                continue
            loss = (
                ((sample.actual - sample.forecast) ** 2).mean()
                if family == "mean"
                else qlike(sample.actual, sample.forecast).mean()
            )
            scores.append(
                {
                    "family": family,
                    "model": model,
                    "validation_loss": float(loss),
                    "tie_priority": priority,
                }
            )
    winners = {}
    for family in ["mean", "variance"]:
        eligible = [s for s in scores if s["family"] == family]
        if not eligible:
            raise RuntimeError(f"no eligible {family} model with zero validation fallbacks")
        best = min(eligible, key=lambda s: (s["validation_loss"], s["tie_priority"]))
        winners[family] = best["model"]
    return winners, scores


def validate_ledger(ledger):
    if ledger.duplicated(["ticker", "target", "family", "model"]).any():
        raise ValueError("duplicate forecasts")
    if not (
        (ledger.fit_end <= ledger.origin)
        & (ledger.last_observation == ledger.origin)
        & (ledger.origin < ledger.target)
    ).all():
        raise ValueError("invalid forecast information dates")
    if not np.isfinite(ledger[["forecast", "actual", "return_actual"]].to_numpy()).all():
        raise ValueError("nonfinite forecast or outcome")
    variance = ledger.loc[ledger.family == "variance"]
    if (variance.forecast <= 0).any() or not np.isfinite(variance[["q01", "q05"]]).all().all():
        raise ValueError("invalid variance or quantile")
    counts = ledger.groupby(["ticker", "phase", "family", "model"]).size()
    for _, sample in counts.groupby(level=["ticker", "phase"]):
        if sample.nunique() != 1:
            raise ValueError("models have different forecast coverage")
    for _, sample in ledger.groupby(["ticker", "phase"]):
        reference = None
        for _, model in sample.groupby(["family", "model"]):
            dates = model.sort_values("target")[["origin", "target"]].reset_index(drop=True)
            if reference is None:
                reference = dates
            elif not dates.equals(reference):
                raise ValueError("models have different forecast dates")


def run_forecasts(root, phase="all"):
    root = Path(root)
    config = json.loads((root / "config.json").read_text())
    returns = load_returns(config, root / "data")
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    if phase in {"all", "validation"}:
        sample = (
            returns.loc[returns.ticker == config["primary_ticker"]].set_index("date").return_pct
        )
        # Forecasting validation receives no test-period observations.
        sample = sample.loc[: config["validation_end"]]
        ledger, fits = forecast_asset(
            sample,
            config,
            config["validation_start"],
            config["validation_end"],
            config["primary_ticker"],
            "validation",
        )
        validate_ledger(ledger)
        ledger.to_parquet(reports / "validation.parquet", index=False)
        fits.to_csv(reports / "validation_fits.csv", index=False)
        winners, scores = select_models(ledger)
        selection = {
            "selected": winners,
            "validation_scores": scores,
            "config_sha256": sha256(root / "config.json"),
            "design_sha256": sha256(root / "docs/research_design.md"),
            "data_sha256": sha256(root / "data/prices.parquet"),
            "validation_sha256": sha256(reports / "validation.parquet"),
            "validation_last_target": str(ledger.target.max().date()),
            "test_results_used": False,
            "forecast_source_hashes": forecast_source_hashes(),
        }
        (reports / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
        print("Validation selection:", winners, flush=True)
    if phase in {"all", "test"}:
        selection = json.loads((reports / "selection.json").read_text())
        if selection["forecast_source_hashes"] != forecast_source_hashes():
            raise ValueError("forecast implementation changed; rerun validation")
        for key, path in [
            ("config_sha256", root / "config.json"),
            ("design_sha256", root / "docs/research_design.md"),
            ("data_sha256", root / "data/prices.parquet"),
            ("validation_sha256", reports / "validation.parquet"),
        ]:
            if selection[key] != sha256(path):
                raise ValueError("selection inputs changed; rerun validation")
        ledgers, logs = [], []
        for ticker in config["tickers"]:
            series = returns.loc[returns.ticker == ticker].set_index("date").return_pct
            ledger, fits = forecast_asset(
                series, config, config["test_start"], config["sample_end"], ticker, "test"
            )
            validate_ledger(ledger)
            ledgers.append(ledger)
            logs.append(fits)
            print(f"Test forecasts completed: {ticker}", flush=True)
        pd.concat(ledgers).to_parquet(reports / "test.parquet", index=False)
        pd.concat(logs).to_csv(reports / "test_fits.csv", index=False)
        manifest = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in [
                    "numpy",
                    "pandas",
                    "scipy",
                    "statsmodels",
                    "arch",
                    "exchange-calendars",
                ]
            },
            "config_sha256": sha256(root / "config.json"),
            "selection_sha256": sha256(reports / "selection.json"),
            "data_sha256": sha256(root / "data/prices.parquet"),
            "files": {
                name: sha256(reports / name)
                for name in [
                    "validation.parquet",
                    "test.parquet",
                    "validation_fits.csv",
                    "test_fits.csv",
                ]
            },
        }
        (reports / "forecast_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
