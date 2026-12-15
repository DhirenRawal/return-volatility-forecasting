# Files and fields

## Price snapshot

`data/*_provider.csv` preserves each provider response, including OHLC, adjusted
close, volume, and corporate actions. Session labels are timezone-naive exchange
dates. `data/prices.parquet` is the normalized subset: date, ticker, close,
adj_close, volume, dividends, splits. The manifest records request options,
retrieval time, provider-library version, and hashes. Repair is disabled. The
XNYS calendar is checked before return calculation; no prices are filled and
no return gaps are compressed into adjacent sessions.

The full calendar includes the December 2004 warmup. Model observations start
in 2005. Adjustments are the provider's retrospectively available convention,
not a point-in-time total-return database. The request uses an exclusive end
date one calendar day after the configured sample end.

## Forecast ledger

Stored in `reports/validation.parquet`, `reports/test.parquet`, and the combined
`reports/forecast_ledger.csv.gz`. One row per ticker, family, model, and target.

| Field | Definition |
|---|---|
| ticker | Asset identifier |
| phase | validation or test |
| family | mean or variance |
| model | Forecast implementation |
| origin | Close after which the forecast is issued |
| target | Next session whose return is forecast |
| fit_end | Last observation available when parameters were last fitted |
| last_observation | Most recent observation used for filtering or lag inputs |
| n_train | Available return count at parameter fit; AR/mean effective samples exclude the first five observations |
| forecast | Expected percentage return, or variance in squared percentage points |
| status | ok or fallback; no fallback date is omitted |
| nu | Student-t degrees of freedom when applicable |
| q01, q05 | Lower 1% and 5% return quantiles; only variance rows |
| return_actual | Target-session percentage log return, attached after predictions |
| actual | return_actual for mean rows; its square for variance rows |

## Other reports

| File | Contents |
|---|---|
| selection.json | Validation winners, eligible scores, and input/source hashes |
| *_fits.csv | Every scheduled parameter fit, warnings, failures, parameter values |
| forecast_manifest.json | Forecast artifacts, package versions, and selection hash |
| model_scores.csv | Full-phase return and variance scores |
| annual_scores.csv | Test scores split by calendar year; phase column holds the year |
| comparisons.csv | Clark–West and HAC loss comparisons, primary flags and lag choices |
| var_backtests.csv | Quantile loss, breach counts, coverage and independence statistics |
| diagnostics.csv | Initial-training diagnostics and separately labeled test residual diagnostics |
| evaluation_manifest.json | Hashes of evaluated result tables, ledger export, figures and report |
| results.md | Results generated from saved forecasts |

For comparisons, a positive mean_difference favors the candidate. Clark–West's
difference includes an estimation-noise adjustment; DM-HAC's difference is raw
QLIKE improvement. P-values are unadjusted. `ci_low` and `ci_high` use a two-sided
normal 95% interval for that same difference even when the CW p-value is one-sided.
Missing independence statistics indicate unidentified transitions, not successful
calibration. KPSS warnings may indicate p-values outside its lookup-table range.
