# Models and evaluation

## Units and targets

Daily returns are 100 times the adjusted-close log difference. A value of 1 means
one percentage point. Variance is in squared percentage points. Annualized
standard deviations in plots multiply daily standard deviation by sqrt(252);
losses and quantiles are evaluated in daily units.

A driftless random walk in log adjusted prices implies a zero conditional log
return forecast. The historical mean allows a nonzero constant return. AR(p)
includes an intercept and p observed lags. ARMA(1,1) is ARIMA(1,0,1), fitted by
Gaussian likelihood; it does not difference returns a second time. ARMA states
are extended one observation at a time between parameter refits.

Variance models use a common zero conditional-mean approximation. Historical
variance is mean(r²) over available history. Rolling variance is mean(r²) over
the last 63 sessions. These are second-moment estimates without sample demeaning;
their variance interpretation relies on the mean convention. With nonzero true
conditional mean, E[r² | information] = variance + mean². This study does not
claim that squared return is a noise-free realized variance measure.

EWMA updates h[t+1] = lambda*h[t] + (1-lambda)*r[t]². Its first 63 returns
initialize h; thereafter only observed returns update it. Both GARCH fits use
h[t+1] = omega + alpha*r[t]² + beta*h[t], with a zero mean. Every scheduled refit
re-filters the available history using the newly estimated parameters.

## Losses and inference

Return losses are squared error and absolute error. OOS R² is one minus the
ratio of total model squared error to total benchmark squared error, on the
same dates. Negative R² means worse realized accuracy. Neither significant
in-sample autocorrelation nor an adjusted-test rejection establishes profitability.

QLIKE is log(h) + y/h, where y=r² and h>0. It remains finite at y=0. For y>0,
the ratio formulation y/h - log(y/h) - 1 differs only by -log(y)-1, independent
of the forecast. All models use identical outcomes and units. Smaller scores
are better; the scores themselves may be negative.

For benchmark forecast f0 and larger-model forecast f1, Clark–West uses
d = (r-f0)² - (r-f1)² + (f0-f1)². The zero model is nested in an AR with its
intercept and lag coefficients constrained to zero. Positive adjusted d supports
the larger model; the reported p-value is one-sided. Raw RMSE is kept separately.
The test is used for the AR models, not automatically extended to ARMA.

The DM-HAC table uses d = QLIKE(benchmark) - QLIKE(candidate). Its positive sign
favors the candidate and its p-value is two-sided. Both tests estimate the mean
difference's standard error from Bartlett-weighted autocovariances, using lag 5
and no small-sample degrees-of-freedom correction. Variance comparisons also
show lags 0, 10, and 21. Degenerate loss differences receive no p-value.

Inference uses conventional asymptotic approximations. Heavy tails, persistent
losses, structural changes, repeated parameter estimation, and nested/boundary
restrictions complicate interpretation. In particular, EWMA has omega=0 and
alpha+beta=1 in the GARCH recursion. The HAC comparison is not a universal
correction for that boundary. Secondary comparisons are labeled exploratory;
there is no familywise error guarantee. Year-level losses show stability without
selecting a favorable subperiod. Diagnostic test references are also conventional;
failure to reject is not evidence that observations are independent.

## Tail forecasts

The lower return quantile is q[a] = sqrt(h) * z[a] under the zero-mean convention.
Benchmarks and normal GARCH use standard normal z. Student-t GARCH uses
z[a] = sqrt((nu-2)/nu) * t_ppf(a,nu), with nu>2. The unscaled Student-t distribution
has variance nu/(nu-2); using it directly would mis-scale the forecast.

The ledger records negative lower-return thresholds, not a positive-loss VaR
number. A breach is r < q[a]. Positive-loss VaR is -q[a]. Pinball loss is
(a - 1[r < q[a]]) * (r-q[a]); smaller is better.

Kupiec compares the breach frequency to a. Christoffersen independence compares
an iid hit process with a first-order Markov alternative; conditional coverage
adds the unconditional and independence likelihood-ratio statistics. Their
asymptotic reference degrees of freedom are 1, 1, and 2. Exact two-sided binomial
coverage p-values are also reported. This exact coverage test assumes independent
hits under its null and does not replace a dependence check.

Zero count times log zero is evaluated by its limiting value zero. If either
outgoing transition row has no observations, the independence statistic is
unidentified and is NA. A sparse-breach flag marks fewer than five breaches.
Even a six-year 1% backtest contains few tail observations. Neither a large
p-value nor a breach count close to expectation proves good risk forecasts.

## References

- Clark and West (2007), Approximately normal tests for equal predictive accuracy
  in nested models. DOI: 10.1016/j.jeconom.2006.05.023.
- Diebold and Mariano (1995), Comparing predictive accuracy.
  DOI: 10.1080/07350015.1995.10524599.
- Patton (2011), Volatility forecast comparison using imperfect volatility proxies.
  DOI: 10.1016/j.jeconom.2010.03.034.
- Kupiec (1995), Techniques for verifying the accuracy of risk measurement models.
  Journal of Derivatives 3(2), 73–84.
- Christoffersen (1998), Evaluating interval forecasts.
  DOI: 10.2307/2527341.
- [RiskMetrics technical document, fourth edition](https://www.msci.com/documents/10199/5915b101-4206-4ba0-aee2-3449d5c7e95a)
- [arch forecasting documentation](https://arch.readthedocs.io/en/stable/univariate/univariate_volatility_forecasting.html)
- [statsmodels ARIMA](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html)
- [yfinance historical data](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html)
