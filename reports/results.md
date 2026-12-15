# Walk-forward results

SPY validation selected **ar_5** for returns and **garch_normal** for variance. These specifications were transferred to QQQ and TLT.

## Return forecasts

RMSE is in daily percentage points; R² compares squared errors with a zero forecast.

| Asset | Model | RMSE | OOS R² vs zero | Fallbacks |
|---|---|---:|---:|---:|
| QQQ | ar_1 | 1.588919 | 1.1202% | 0 |
| QQQ | ar_5 | 1.595488 | 0.3009% | 0 |
| QQQ | arma_11 | 1.591668 | 0.7777% | 0 |
| QQQ | historical_mean | 1.596553 | 0.1677% | 0 |
| QQQ | zero | 1.597893 | 0.0000% | 0 |
| SPY | ar_1 | 1.299833 | 1.6300% | 0 |
| SPY | ar_5 | 1.313387 | -0.4322% | 0 |
| SPY | arma_11 | 1.305471 | 0.7748% | 0 |
| SPY | historical_mean | 1.309654 | 0.1378% | 0 |
| SPY | zero | 1.310558 | 0.0000% | 0 |
| TLT | ar_1 | 1.078169 | -0.2054% | 0 |
| TLT | ar_5 | 1.079349 | -0.4249% | 0 |
| TLT | arma_11 | 1.075122 | 0.3602% | 0 |
| TLT | historical_mean | 1.077641 | -0.1072% | 0 |
| TLT | zero | 1.077064 | 0.0000% | 0 |

## Variance forecasts

Lower mean QLIKE is better. Negative scores are allowed under log(h) + r²/h. Squared returns are a noisy proxy under the common zero-mean convention.

| Asset | Model | Mean QLIKE | Fallbacks |
|---|---|---:|---:|
| QQQ | ewma | 1.667090 | 0 |
| QQQ | garch_normal | 1.629295 | 0 |
| QQQ | garch_t | 1.629218 | 0 |
| QQQ | historical | 2.025534 | 0 |
| QQQ | rolling_63 | 1.798009 | 0 |
| SPY | ewma | 1.109865 | 0 |
| SPY | garch_normal | 1.053729 | 0 |
| SPY | garch_t | 1.058949 | 0 |
| SPY | historical | 1.567134 | 0 |
| SPY | rolling_63 | 1.253942 | 0 |
| TLT | ewma | 0.986605 | 0 |
| TLT | garch_normal | 0.990246 | 0 |
| TLT | garch_t | 0.991709 | 0 |
| TLT | historical | 1.230634 | 0 |
| TLT | rolling_63 | 1.046543 | 0 |

## Primary comparisons

| Family | Candidate | Baseline | Test | Statistic | p-value |
|---|---|---|---|---:|---:|
| mean | ar_5 | zero | Clark-West (one-sided) | 0.844 | 0.1993 |
| variance | garch_normal | ewma | DM-HAC (two-sided) | 3.000 | 0.002701 |

Clark–West concerns adjusted nested-model inference; it does not replace raw RMSE. DM-HAC results compare forecast loss sequences under asymptotic assumptions. EWMA is a boundary GARCH recursion, so its p-value is not a general nested-parameter test. Other comparisons and lag sensitivity are exploratory; p-values are unadjusted.

## SPY tail forecasts

| Model | Tail | Breaches / observations | Expected | Pinball loss | Kupiec p | Independence p |
|---|---:|---:|---:|---:|---:|---:|
| ewma | 1% | 38 / 1508 | 15.08 | 0.048947 | 6.513e-07 | 0.3376 |
| ewma | 5% | 89 / 1508 | 75.40 | 0.145579 | 0.1177 | 0.439 |
| garch_normal | 1% | 32 / 1508 | 15.08 | 0.043403 | 0.0001399 | 0.7098 |
| garch_normal | 5% | 91 / 1508 | 75.40 | 0.138196 | 0.07382 | 0.8198 |
| garch_t | 1% | 23 / 1508 | 15.08 | 0.041961 | 0.05709 | 0.3612 |
| garch_t | 5% | 95 / 1508 | 75.40 | 0.139180 | 0.02575 | 0.6665 |
| historical | 1% | 33 / 1508 | 15.08 | 0.064122 | 6.127e-05 | 0.005135 |
| historical | 5% | 65 / 1508 | 75.40 | 0.163686 | 0.2087 | 0.0793 |
| rolling_63 | 1% | 39 / 1508 | 15.08 | 0.055570 | 2.426e-07 | 0.01875 |
| rolling_63 | 5% | 100 / 1508 | 75.40 | 0.155284 | 0.00553 | 0.1887 |

Exact binomial and joint conditional-coverage results are in var_backtests.csv. Sparse breach counts limit test power; non-rejection does not establish correct calibration. Quantiles use return units; positive-loss VaR is their negative.

## Scope

Daily adjusted-close history downloaded retrospectively; no point-in-time database, transaction costs, or trading-profitability experiment. Outcomes are historical out-of-sample errors under the frozen rules, not proof that markets are efficient or that a forecast will remain useful.
