# Return and Volatility Forecasting

One-session-ahead forecasts for SPY, QQQ, and TLT using AR/ARMA return models
and historical, EWMA, and GARCH variance models. Parameters are estimated on
expanding history; every prediction has a recorded origin and target date.

The sample is 2005–2025. SPY's 2015–2019 walk-forward validation selects an AR
order and a GARCH innovation distribution. The 2020–2025 test applies those
choices to all three assets without retuning. The price snapshot and executed
notebook are included, so inspecting the results requires no live download.

## Results

Validation selected AR(5) and normal GARCH(1,1). The test contains 1,508 sessions
per asset. Results under those selected specifications:

| Asset | AR(5) OOS R² vs zero | GARCH QLIKE | EWMA QLIKE |
|---|---:|---:|---:|
| SPY | -0.4322% | 1.053729 | 1.109865 |
| QQQ | +0.3009% | 1.629295 | 1.667090 |
| TLT | -0.4249% | 0.990246 | 0.986605 |

Negative R² means worse return forecast accuracy. Lower QLIKE is better. AR(5)
did not beat the zero forecast on SPY or TLT. Normal GARCH improved variance
loss on SPY and QQQ but lost to EWMA on TLT. Secondary AR(1) and ARMA results
are reported as well; selecting them after seeing the test would change the study.

SPY's selected AR versus zero has a one-sided Clark–West p-value of 0.1993.
Its selected GARCH versus EWMA has a two-sided HAC loss-comparison p-value of
0.0027 under the stated asymptotic assumptions. Raw forecast errors remain the
performance measures; the adjusted return test does not replace them.

At SPY's 1% tail, normal GARCH had 32 breaches and Student-t had 23, against
15.08 expected. At the 5% tail, Student-t had 95 breaches against 75.40 expected.
The distribution change helped the 1% comparison without solving calibration
at every level. All 1,380 scheduled model fits converged. Starting-value warnings
are retained in the fit logs; no forecast rows used a fallback in the included run.

![Return forecast accuracy](reports/figures/return_accuracy.png)
![Cumulative variance loss improvement over EWMA](reports/figures/qlike_gain.png)

[Executed notebook](notebooks/forecast_study.ipynb) · [Full results](reports/results.md)

## Run

Python 3.12 was used for the included run. From the repository folder on macOS
or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python prepare_data.py
python run_forecasts.py
python run_evaluation.py
python -m pytest -q
python -m notebook notebooks/forecast_study.ipynb
```

`prepare_data.py` verifies the included snapshot. Only `--refresh` requests a
new download; refreshing invalidates the previous selection and requires new
forecasts. Provider history can change. On Windows, activate with
`.venv\Scripts\Activate.ps1` in PowerShell.

`run_forecasts.py` runs validation, saves the selections and input/source hashes,
then runs the test. Separate phases are available with `--phase validation` and
`--phase test`. The latter rejects changed inputs or forecasting source code.
The notebook reads saved reports and checks their hashes. Run all notebook
cells after regenerating the reports. A terminal execution utility is available:

```bash
python scripts/execute_notebook.py
```

## Contents

| Location | Contents |
|---|---|
| `data/` | Provider responses, normalized prices, provenance manifest |
| `src/forecast_study/models.py` | AR, ARMA, GARCH, and standardized tail quantiles |
| `src/forecast_study/engine.py` | Daily state updates, scheduled refits, fallback ledger |
| `src/forecast_study/workflow.py` | Validation selection and forecast artifact checks |
| `src/forecast_study/statistics.py` | QLIKE, pinball loss, HAC/CW and coverage tests |
| `reports/forecast_ledger.csv.gz` | All 57,820 validation and test forecast rows |
| `reports/*_fits.csv` | Fit parameters, warnings, convergence and failure records |
| `tests/` | Future-data perturbations, independent numerical checks, edge cases |

The [research design](docs/research_design.md) specifies the sample, choices,
and primary comparisons. [Methods](docs/methods.md) gives equations and inference
limits. [Data dictionary](docs/data_dictionary.md) defines fields and outputs.

## Scope

Historical adjusted prices can contain revisions; the study is not point-in-time.
Variance forecasts share a zero conditional-mean approximation. Squared returns
are noisy variance proxies. EWMA is a boundary case of the GARCH recursion, so
the HAC forecast comparison is not a general nested-parameter test. Primary and
exploratory comparisons are labeled, and p-values are unadjusted. Sparse tail
observations limit backtest power. There is no costed trading strategy or claim
that any model establishes market efficiency or universal unpredictability.
