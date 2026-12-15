import numpy as np
import pytest
import statsmodels.api as sm
from arch import arch_model
from arch.univariate import StudentsT

from forecast_study.models import (
    fit_ar,
    fit_arma,
    fit_garch,
    lower_quantile,
    next_variance,
    predict_ar,
)


@pytest.mark.parametrize("p", [1, 5])
def test_ar_matches_ols(series, p):
    y = series.to_numpy()
    x = np.column_stack([np.ones(len(y) - 5)] + [y[5 - i : len(y) - i] for i in range(1, p + 1)])
    reference = sm.OLS(y[5:], x).fit()
    coefficients = fit_ar(y, p)
    np.testing.assert_allclose(coefficients, reference.params, rtol=1e-12, atol=1e-12)
    assert predict_ar(coefficients, y) == pytest.approx(
        reference.predict(np.r_[1, y[-p:][::-1]])[0]
    )


@pytest.mark.parametrize("dist", ["normal", "t"])
def test_garch_recursion_matches_arch_forecast(series, dist):
    y = series.to_numpy()
    parameters, h = fit_garch(y, dist, 500)
    reference = arch_model(
        y, mean="Zero", p=1, q=1, dist="normal" if dist == "normal" else "StudentsT", rescale=False
    ).fix(list(parameters.values()))
    expected = reference.forecast(horizon=1).variance.iloc[-1, 0]
    assert next_variance(parameters, h, y[-1]) == pytest.approx(expected, rel=1e-10)


def test_arma_state_update_matches_full_filter(series):
    result = fit_arma(series.iloc[:600], 500)
    extended = result
    for observation in series.iloc[600:610]:
        extended = extended.extend([observation])
    reference = result.model.clone(series.iloc[:610].to_numpy()).filter(result.params)
    assert extended.forecast(1)[0] == pytest.approx(reference.forecast(1)[0], abs=1e-10)


@pytest.mark.parametrize("nu", [3.0, 8.0, 30.0])
@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_student_quantile_matches_arch(nu, alpha):
    reference = StudentsT().ppf(alpha, [nu])
    assert lower_quantile(4.0, alpha, nu) == pytest.approx(2 * reference)


@pytest.mark.parametrize("h,a,nu", [(0, 0.01, None), (1, 0, None), (1, 0.05, 2), (1, 0.05, np.inf)])
def test_invalid_quantile_settings(h, a, nu):
    with pytest.raises(ValueError):
        lower_quantile(h, a, nu)
