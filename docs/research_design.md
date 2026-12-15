# Forecast design

This document and config.json define the experiment before its final test is run.
It is an internal analysis specification, not an externally registered study.

## Sample and information set

SPY is the primary asset; QQQ and TLT are secondary checks. Use daily adjusted
close log returns in percentage units, 100 * log(P[t] / P[t-1]), from 2005 through
2025. December 2004 prices provide the initial return. The downloaded snapshot
can contain provider revisions and retrospective adjustments: this is a historical
pseudo-out-of-sample exercise, not a point-in-time trading simulation.

Initial estimation: 2005–2014. Validation targets: 2015–2019. Test targets:
2020–2025. Every origin is the preceding exchange session's close. Estimates
use returns through that origin only. Model states receive new observations
daily; AR, ARMA, and GARCH parameters are refit every 21 target sessions. The
refit counter restarts at the beginning of each phase. Expanding means and
second moments, rolling moments, and EWMA update daily.

## Return forecasts

Report zero, expanding historical mean, AR(1), AR(5), and ARMA(1,1). AR models
include an intercept and are fitted by least squares with a common holdback
of five sessions. ARMA uses a stationary, invertible Gaussian likelihood with
an intercept, d=0. The primary AR order minimizes SPY validation RMSE among
AR(1) and AR(5) with no validation fallback observations. Ties favor fewer lags.
ARMA is secondary and does not receive a Clark–West interpretation.

## Variance and quantiles

Use a common zero conditional-mean convention for the variance study. The target
is squared return, a noisy proxy for variance under that assumption. Historical
and rolling estimates average squared returns without demeaning. The rolling
window is fixed at 63 sessions. EWMA lambda is fixed at 0.94, initialized from
the first 63 sample returns. No validation optimization of either benchmark.

Fit zero-mean GARCH(1,1) with normal and standardized Student-t innovations.
The Student-t degrees of freedom are estimated from the available training
sample at every refit. Choose the primary GARCH by SPY validation mean QLIKE
among models with no validation fallback observations. Ties favor normal.
Selection is written to selection.json with config and validation-ledger hashes
before any test forecasting. Both selected specifications are transferred to
QQQ and TLT without retuning. Test-period observations enter subsequent fits
only after becoming available. Data updates require a new validation run.

All variance models produce 1% and 5% lower-return quantiles. Benchmarks use
normal quantiles; Student-t GARCH uses unit-variance Student-t quantiles. A
breach is return < forecast quantile. VaR in positive-loss units is -quantile;
the ledger stores the return quantile to avoid sign ambiguity.

## Evaluation

Return RMSE is primary; also report MAE and OOS R-squared versus zero and the
expanding-mean forecast. Keep raw errors even when an adjusted test rejects.
For the selected AR versus zero, report a one-sided Clark–West statistic with
a Bartlett/Newey–West long-run variance, fixed lag 5. Historical-mean comparisons
are secondary; its mean uses the same five-session holdback as the AR fits.

Variance loss is log(h) + return_squared/h, with finite h > 0. This handles zero
returns. Also report variance MSE. Use a two-sided HAC/Diebold–Mariano-style
test of the mean QLIKE loss difference; positive differences favor the candidate.
Lag 5 is primary, with 0, 10, and 21 as sensitivity checks. These are asymptotic
forecast-sequence comparisons assuming a stable, finite-variance loss difference.
EWMA is a boundary case of the GARCH recursion, so do not interpret its HAC
p-value as a general nested-parameter test. Primary variance interpretation
includes raw loss differences and their stability across years.

There are two predeclared primary comparisons, both on SPY: selected AR versus
zero and selected GARCH versus EWMA. Other assets, model pairs, and lag choices
are secondary. P-values are unadjusted and are not a license to select a winner
from the secondary table. No trading-profitability conclusion is tested.

Quantile evaluation reports pinball loss, counts, expected counts, exact binomial
coverage p-values, Kupiec asymptotic unconditional coverage, and Christoffersen
first-order independence and joint conditional coverage. Empty transition rows
make independence unidentified; report NA, not a fabricated pass. Sparse breaches
limit power. A non-rejection does not establish calibration.

## Numerical failures

Failed AR or ARMA fits use zero until the next scheduled refit. Failed GARCH
fits use the current EWMA forecast with normal quantiles until the next refit.
Never drop a failed forecast date. Fit warnings, estimates, and convergence
codes are saved; every fallback is marked in the ledger. Primary selections
must have no validation fallbacks. Test results include any subsequent failures.

No outcome is specified in advance. Returns may or may not beat their benchmarks;
GARCH may or may not beat EWMA or improve tail calibration.
