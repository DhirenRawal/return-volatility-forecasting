import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, kpss

from .data import load_returns, sha256
from .statistics import clark_west, coverage_tests, hac_mean_test, pinball, qlike
from .workflow import validate_ledger


def summarize(ledger):
    rows = []
    for (ticker, phase, family), group in ledger.groupby(["ticker", "phase", "family"]):
        wide = group.pivot(index="target", columns="model", values="forecast")
        actual = group.drop_duplicates("target").set_index("target").actual.reindex(wide.index)
        for model, prediction in wide.items():
            error = actual - prediction
            row = {
                "ticker": ticker,
                "phase": phase,
                "family": family,
                "model": model,
                "n": len(actual),
                "mse": float(np.mean(error**2)),
                "fallbacks": int(group.loc[group.model == model, "status"].ne("ok").sum()),
            }
            if family == "mean":
                row.update(
                    rmse=float(np.sqrt(row["mse"])),
                    mae=float(np.mean(abs(error))),
                    r2_zero=1 - row["mse"] / float(np.mean(actual**2))
                    if np.mean(actual**2) > 0
                    else np.nan,
                    r2_historical=1
                    - row["mse"] / float(np.mean((actual - wide.historical_mean) ** 2))
                    if np.mean((actual - wide.historical_mean) ** 2) > 0
                    else np.nan,
                )
            else:
                row["qlike"] = float(np.mean(qlike(actual, prediction)))
            rows.append(row)
    return pd.DataFrame(rows)


def comparisons(ledger, selection, config):
    rows = []
    test = ledger.loc[ledger.phase == "test"]
    for (ticker, family), sample in test.groupby(["ticker", "family"]):
        wide = sample.pivot(index="target", columns="model", values="forecast")
        actual = (
            sample.drop_duplicates("target")
            .set_index("target")
            .actual.reindex(wide.index)
            .to_numpy()
        )
        if family == "mean":
            for model in ["ar_1", "ar_5"]:
                for baseline in ["zero", "historical_mean"]:
                    result = clark_west(actual, wide[baseline], wide[model], config["hac_lags"])
                    rows.append(
                        {
                            "ticker": ticker,
                            "family": family,
                            "candidate": model,
                            "baseline": baseline,
                            "test": "Clark-West (one-sided)",
                            "primary": ticker == config["primary_ticker"]
                            and model == selection["mean"]
                            and baseline == "zero",
                            **result,
                        }
                    )
        else:
            for model in ["garch_normal", "garch_t", "rolling_63", "historical"]:
                d = qlike(actual, wide.ewma) - qlike(actual, wide[model])
                for lags in sorted({0, config["hac_lags"], 10, 21}):
                    result = hac_mean_test(d, lags)
                    rows.append(
                        {
                            "ticker": ticker,
                            "family": family,
                            "candidate": model,
                            "baseline": "ewma",
                            "test": "DM-HAC (two-sided)",
                            "primary": ticker == config["primary_ticker"]
                            and model == selection["variance"]
                            and lags == config["hac_lags"],
                            **result,
                        }
                    )
    return pd.DataFrame(rows)


def tail_scores(ledger):
    rows = []
    for (ticker, phase, model), sample in ledger.loc[ledger.family == "variance"].groupby(
        ["ticker", "phase", "model"]
    ):
        sample = sample.sort_values("target")
        for alpha, column in [(0.01, "q01"), (0.05, "q05")]:
            result = coverage_tests(
                sample.return_actual.to_numpy() < sample[column].to_numpy(), alpha
            )
            rows.append(
                {
                    "ticker": ticker,
                    "phase": phase,
                    "model": model,
                    "alpha": alpha,
                    "pinball_loss": float(
                        pinball(sample.return_actual, sample[column], alpha).mean()
                    ),
                    **result,
                }
            )
    return pd.DataFrame(rows)


def diagnostics(returns, config, ledger):
    rows = []
    for ticker, sample in returns.groupby("ticker"):
        train = sample.loc[sample.date < config["validation_start"]]
        for variable, values in [
            ("log_adjusted_close", np.log(train.adj_close)),
            ("return_pct", train.return_pct),
        ]:
            with warnings.catch_warnings(record=True) as notes:
                warnings.simplefilter("always")
                a = adfuller(values, regression="c", autolag="AIC")
                k = kpss(values, regression="c", nlags="auto")
            rows.append(
                {
                    "ticker": ticker,
                    "sample": "initial_training",
                    "variable": variable,
                    "adf_stat": a[0],
                    "adf_pvalue": a[1],
                    "kpss_stat": k[0],
                    "kpss_pvalue": k[1],
                    "warnings": " | ".join(str(w.message) for w in notes),
                }
            )
        for variable, values in [
            ("return_pct", train.return_pct),
            ("squared_return", train.return_pct**2),
        ]:
            lb = acorr_ljungbox(values, lags=[20], return_df=True).iloc[0]
            rows.append(
                {
                    "ticker": ticker,
                    "sample": "initial_training",
                    "variable": variable,
                    "lb20_stat": lb.lb_stat,
                    "lb20_pvalue": lb.lb_pvalue,
                }
            )
        lm = het_arch(train.return_pct - train.return_pct.mean(), nlags=10)
        rows.append(
            {
                "ticker": ticker,
                "sample": "initial_training",
                "variable": "centered_return",
                "arch_lm10_stat": lm[0],
                "arch_lm10_pvalue": lm[1],
            }
        )
    for (ticker, model), sample in ledger.loc[
        (ledger.phase == "test") & (ledger.family == "variance")
    ].groupby(["ticker", "model"]):
        z = sample.return_actual / np.sqrt(sample.forecast)
        lb = acorr_ljungbox(z**2, lags=[20], return_df=True).iloc[0]
        rows.append(
            {
                "ticker": ticker,
                "sample": "test_diagnostic_only",
                "variable": f"{model}_standardized_squared",
                "lb20_stat": lb.lb_stat,
                "lb20_pvalue": lb.lb_pvalue,
            }
        )
    return pd.DataFrame(rows)


def run_evaluation(root):
    root = Path(root)
    reports = root / "reports"
    manifest = json.loads((reports / "forecast_manifest.json").read_text())
    config = json.loads((root / "config.json").read_text())
    if (
        sha256(root / "config.json") != manifest["config_sha256"]
        or sha256(root / "data/prices.parquet") != manifest["data_sha256"]
    ):
        raise ValueError("forecast inputs changed")
    if sha256(reports / "selection.json") != manifest["selection_sha256"]:
        raise ValueError("selection hash changed")
    for name, digest in manifest["files"].items():
        if sha256(reports / name) != digest:
            raise ValueError(f"forecast artifact changed: {name}")
    selection = json.loads((reports / "selection.json").read_text())
    if sha256(root / "docs/research_design.md") != selection["design_sha256"]:
        raise ValueError("research design changed")
    ledger = pd.concat(
        [
            pd.read_parquet(reports / "validation.parquet"),
            pd.read_parquet(reports / "test.parquet"),
        ],
        ignore_index=True,
    )
    validate_ledger(ledger)
    tables = {
        "model_scores": summarize(ledger),
        "comparisons": comparisons(ledger, selection["selected"], config),
        "var_backtests": tail_scores(ledger),
        "diagnostics": diagnostics(load_returns(config, root / "data"), config, ledger),
    }
    annual = ledger.loc[ledger.phase == "test"].copy()
    annual["phase"] = annual.target.dt.year.astype(str)
    tables["annual_scores"] = summarize(annual)
    for name, table in tables.items():
        table.to_csv(reports / f"{name}.csv", index=False)
    ledger.to_csv(
        reports / "forecast_ledger.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    from .plots import make_figures

    make_figures(ledger, tables, selection["selected"], reports / "figures")
    write_results(tables, selection, root)
    artifacts = (
        list(reports.glob("*.csv"))
        + list(reports.glob("*.gz"))
        + list((reports / "figures").glob("*.png"))
        + [reports / "results.md"]
    )
    evaluation_manifest = {
        "forecast_manifest_sha256": sha256(reports / "forecast_manifest.json"),
        "files": {str(p.relative_to(reports)): sha256(p) for p in sorted(artifacts)},
    }
    (reports / "evaluation_manifest.json").write_text(
        json.dumps(evaluation_manifest, indent=2) + "\n"
    )
    print(f"Evaluated {len(ledger):,} forecast rows; {len(tables)} result tables.")


def write_results(tables, selection, root):
    scores = tables["model_scores"]
    test = scores.loc[scores.phase == "test"]
    chosen = selection["selected"]
    text = [
        "# Walk-forward results",
        "",
        f"SPY validation selected **{chosen['mean']}** for returns and **{chosen['variance']}** for variance. These specifications were transferred to QQQ and TLT.",
        "",
        "## Return forecasts",
        "",
        "RMSE is in daily percentage points; R² compares squared errors with a zero forecast.",
        "",
        "| Asset | Model | RMSE | OOS R² vs zero | Fallbacks |",
        "|---|---|---:|---:|---:|",
    ]
    for row in test.loc[test.family == "mean"].itertuples():
        text.append(
            f"| {row.ticker} | {row.model} | {row.rmse:.6f} | {row.r2_zero:.4%} | {row.fallbacks} |"
        )
    text += [
        "",
        "## Variance forecasts",
        "",
        "Lower mean QLIKE is better. Negative scores are allowed under log(h) + r²/h. Squared returns are a noisy proxy under the common zero-mean convention.",
        "",
        "| Asset | Model | Mean QLIKE | Fallbacks |",
        "|---|---|---:|---:|",
    ]
    for row in test.loc[test.family == "variance"].itertuples():
        text.append(f"| {row.ticker} | {row.model} | {row.qlike:.6f} | {row.fallbacks} |")
    text += [
        "",
        "## Primary comparisons",
        "",
        "| Family | Candidate | Baseline | Test | Statistic | p-value |",
        "|---|---|---|---|---:|---:|",
    ]
    for row in tables["comparisons"].loc[lambda x: x.primary].itertuples():
        text.append(
            f"| {row.family} | {row.candidate} | {row.baseline} | {row.test} | {row.statistic:.3f} | {row.pvalue:.4g} |"
        )
    text += [
        "",
        "Clark–West concerns adjusted nested-model inference; it does not replace raw RMSE. DM-HAC results compare forecast loss sequences under asymptotic assumptions. EWMA is a boundary GARCH recursion, so its p-value is not a general nested-parameter test. Other comparisons and lag sensitivity are exploratory; p-values are unadjusted.",
        "",
        "## SPY tail forecasts",
        "",
        "| Model | Tail | Breaches / observations | Expected | Pinball loss | Kupiec p | Independence p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    tail = tables["var_backtests"].loc[lambda x: (x.ticker == "SPY") & (x.phase == "test")]
    for row in tail.itertuples():
        ind = f"{row.independence_pvalue:.4g}" if np.isfinite(row.independence_pvalue) else "NA"
        text.append(
            f"| {row.model} | {row.alpha:.0%} | {row.breaches} / {row.n} | {row.expected_breaches:.2f} | {row.pinball_loss:.6f} | {row.kupiec_pvalue:.4g} | {ind} |"
        )
    text += [
        "",
        "Exact binomial and joint conditional-coverage results are in var_backtests.csv. Sparse breach counts limit test power; non-rejection does not establish correct calibration. Quantiles use return units; positive-loss VaR is their negative.",
        "",
        "## Scope",
        "",
        "Daily adjusted-close history downloaded retrospectively; no point-in-time database, transaction costs, or trading-profitability experiment. Outcomes are historical out-of-sample errors under the frozen rules, not proof that markets are efficient or that a forecast will remain useful.",
        "",
    ]
    (root / "reports/results.md").write_text("\n".join(text))
