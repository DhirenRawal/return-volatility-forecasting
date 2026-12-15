import numpy as np
import pytest
import statsmodels.api as sm
from scipy.stats import chi2, norm

from forecast_study.statistics import clark_west, coverage_tests, hac_mean_test, pinball, qlike


def test_zero_return_qlike():
    assert qlike(0.0, 0.25) == pytest.approx(np.log(0.25))
    assert np.isfinite(qlike([0.0, 0.0], [0.25, 2.0])).all()


def test_qlike_ranking_equivalence():
    y = np.array([0.1, 1.0, 3.0])
    a, b = np.array([0.2, 0.8, 2.0]), np.array([0.3, 1.2, 4.0])

    def traditional(h):
        return y / h - np.log(y / h) - 1

    np.testing.assert_allclose(qlike(y, a) - qlike(y, b), traditional(a) - traditional(b))


@pytest.mark.parametrize("y,h", [(0, 0), (1, -1), (-1, 1), (np.nan, 1), (1, np.inf)])
def test_qlike_rejects_invalid_values(y, h):
    with pytest.raises(ValueError):
        qlike(y, h)


def test_hac_matches_statsmodels():
    d = np.random.default_rng(8).normal(size=200)
    d[1:] += 0.5 * d[:-1]
    for lag in [0, 5, 10]:
        own = hac_mean_test(d, lag)
        reference = sm.OLS(d, np.ones(len(d))).fit(
            cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False}, use_t=False
        )
        assert own["se"] == pytest.approx(reference.bse[0])
        assert own["pvalue"] == pytest.approx(reference.pvalues[0])


def test_cw_adjustment_and_one_sided_pvalue():
    rng = np.random.default_rng(4)
    y, f0, f1 = rng.normal(size=(3, 80))
    result = clark_west(y, f0, f1, lags=5)
    expected = (y - f0) ** 2 - (y - f1) ** 2 + (f0 - f1) ** 2
    assert result["mean_difference"] == pytest.approx(expected.mean())
    assert result["pvalue"] == pytest.approx(norm.sf(result["statistic"]))


def test_degenerate_hac_has_no_fabricated_significance():
    assert hac_mean_test(np.zeros(100))["status"] == "degenerate_loss_difference"
    assert np.isnan(clark_west(np.arange(100), np.zeros(100), np.zeros(100))["pvalue"])


def test_kupiec_known_count():
    hits = np.zeros(100, int)
    hits[[10, 20, 40, 60, 80]] = 1
    result = coverage_tests(hits, 0.05)
    assert result["kupiec_lr"] == pytest.approx(0, abs=1e-12)
    assert result["kupiec_pvalue"] == pytest.approx(1)
    assert sum(result[k] for k in ["n00", "n01", "n10", "n11"]) == 99
    assert result["conditional_pvalue"] == pytest.approx(
        chi2.sf(result["kupiec_lr"] + result["independence_lr"], 2)
    )


@pytest.mark.parametrize("hits", [np.zeros(100), np.ones(100)])
def test_no_or_all_breaches(hits):
    result = coverage_tests(hits, 0.01)
    assert np.isfinite(result["kupiec_lr"])
    assert result["independence_status"] == "unidentified_transition_row"
    assert np.isnan(result["conditional_pvalue"])


def test_clustered_breaches_detected():
    hits = np.zeros(1000, int)
    hits[500:550] = 1
    result = coverage_tests(hits, 0.05)
    assert result["kupiec_pvalue"] == pytest.approx(1)
    assert result["independence_pvalue"] < 1e-10


def test_pinball_reference_values():
    np.testing.assert_allclose(pinball([-2, 1], [-1, -1], 0.05), [0.95, 0.1])
