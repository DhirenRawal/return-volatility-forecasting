import numpy as np
from scipy.special import xlogy
from scipy.stats import binomtest, chi2, norm


def qlike(actual_squared, variance):
    y, h = np.broadcast_arrays(np.asarray(actual_squared, float), np.asarray(variance, float))
    if not np.isfinite(y).all() or not np.isfinite(h).all() or (y < 0).any() or (h <= 0).any():
        raise ValueError("QLIKE requires finite nonnegative outcomes and positive variance")
    return np.log(h) + y / h


def pinball(actual, quantile, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    error = np.asarray(actual) - np.asarray(quantile)
    if not np.isfinite(error).all():
        raise ValueError("nonfinite quantile errors")
    return (alpha - (error < 0)) * error


def hac_mean_test(values, lags=5, one_sided=False):
    d = np.asarray(values, dtype=float)
    if d.ndim != 1 or len(d) < 3 or not np.isfinite(d).all():
        raise ValueError("finite one-dimensional loss differences required")
    if isinstance(lags, bool) or not isinstance(lags, int) or not 0 <= lags < len(d):
        raise ValueError("invalid HAC lag")
    centered, n = d - d.mean(), len(d)
    long_run = np.dot(centered, centered) / n
    for lag in range(1, lags + 1):
        long_run += 2 * (1 - lag / (lags + 1)) * np.dot(centered[lag:], centered[:-lag]) / n
    base = {"mean_difference": float(d.mean()), "n": n, "hac_lags": lags}
    if long_run <= 0:
        return {
            **base,
            "se": np.nan,
            "statistic": np.nan,
            "pvalue": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "status": "degenerate_loss_difference",
        }
    se = np.sqrt(long_run / n)
    statistic = d.mean() / se
    pvalue = norm.sf(statistic) if one_sided else 2 * norm.sf(abs(statistic))
    return {
        **base,
        "se": float(se),
        "statistic": float(statistic),
        "pvalue": float(pvalue),
        "ci_low": float(d.mean() - norm.ppf(0.975) * se),
        "ci_high": float(d.mean() + norm.ppf(0.975) * se),
        "status": "ok",
    }


def clark_west(actual, restricted, unrestricted, lags=5):
    y, f0, f1 = np.broadcast_arrays(
        np.asarray(actual, float), np.asarray(restricted, float), np.asarray(unrestricted, float)
    )
    adjusted = (y - f0) ** 2 - (y - f1) ** 2 + (f0 - f1) ** 2
    return hac_mean_test(adjusted, lags, one_sided=True)


def _bernoulli_ll(zeros, ones, probability):
    return float(xlogy(zeros, 1 - probability) + xlogy(ones, probability))


def coverage_tests(breaches, alpha):
    hits = np.asarray(breaches)
    if hits.ndim != 1 or len(hits) < 2 or not np.isin(hits, [0, 1]).all() or not 0 < alpha < 1:
        raise ValueError("binary hit series of length >= 2 and valid alpha required")
    hits = hits.astype(int)
    n, count = len(hits), int(hits.sum())
    lr_uc = max(
        0.0,
        2 * (_bernoulli_ll(n - count, count, count / n) - _bernoulli_ll(n - count, count, alpha)),
    )
    transitions = np.bincount(2 * hits[:-1] + hits[1:], minlength=4)
    n00, n01, n10, n11 = [int(x) for x in transitions]
    result = {
        "n": n,
        "breaches": count,
        "expected_breaches": n * alpha,
        "breach_rate": count / n,
        "kupiec_lr": lr_uc,
        "kupiec_pvalue": float(chi2.sf(lr_uc, 1)),
        "exact_binomial_pvalue": float(binomtest(count, n, alpha).pvalue),
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "sparse_breaches": count < 5,
    }
    if n00 + n01 == 0 or n10 + n11 == 0:
        return {
            **result,
            "independence_lr": np.nan,
            "independence_pvalue": np.nan,
            "conditional_lr": np.nan,
            "conditional_pvalue": np.nan,
            "independence_status": "unidentified_transition_row",
        }
    pooled = (n01 + n11) / (n - 1)
    unrestricted = _bernoulli_ll(n00, n01, n01 / (n00 + n01)) + _bernoulli_ll(
        n10, n11, n11 / (n10 + n11)
    )
    restricted = _bernoulli_ll(n00 + n10, n01 + n11, pooled)
    lr_ind = max(0.0, 2 * (unrestricted - restricted))
    return {
        **result,
        "independence_lr": lr_ind,
        "independence_pvalue": float(chi2.sf(lr_ind, 1)),
        "conditional_lr": lr_uc + lr_ind,
        "conditional_pvalue": float(chi2.sf(lr_uc + lr_ind, 2)),
        "independence_status": "ok",
    }
