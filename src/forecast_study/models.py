import numpy as np
from arch import arch_model
from scipy.stats import norm, t
from statsmodels.tsa.arima.model import ARIMA


def fit_ar(history, order, holdback=5):
    y = np.asarray(history, float)
    if not 1 <= order <= holdback < len(y):
        raise ValueError("invalid AR order or history")
    x = np.column_stack(
        [np.ones(len(y) - holdback)]
        + [y[holdback - lag : len(y) - lag] for lag in range(1, order + 1)]
    )
    coefficients, _, rank, _ = np.linalg.lstsq(x, y[holdback:], rcond=None)
    if rank != x.shape[1] or not np.isfinite(coefficients).all():
        raise ValueError("singular AR regression")
    return coefficients


def predict_ar(coefficients, history):
    p = len(coefficients) - 1
    return float(np.dot(coefficients, np.r_[1.0, np.asarray(history)[-p:][::-1]]))


def fit_arma(history, maxiter):
    result = ARIMA(np.asarray(history), order=(1, 0, 1), trend="c").fit(
        method_kwargs={"maxiter": maxiter}
    )
    if not result.mle_retvals.get("converged", False):
        raise RuntimeError("ARMA optimizer did not converge")
    return result


def fit_garch(history, distribution, maxiter):
    result = arch_model(
        np.asarray(history),
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        dist="normal" if distribution == "normal" else "StudentsT",
        rescale=False,
    ).fit(disp="off", show_warning=False, options={"maxiter": maxiter, "ftol": 1e-8})
    if result.convergence_flag != 0:
        raise RuntimeError(f"GARCH convergence flag {result.convergence_flag}")
    parameters = result.params.to_dict()
    if (
        not np.isfinite(list(parameters.values())).all()
        or parameters["omega"] <= 0
        or parameters["alpha[1]"] < 0
        or parameters["beta[1]"] < 0
        or parameters["alpha[1]"] + parameters["beta[1]"] > 1 + 1e-8
    ):
        raise ValueError("invalid GARCH parameters")
    return parameters, float(result.conditional_volatility[-1] ** 2)


def next_variance(parameters, previous_variance, observed_return):
    return (
        parameters["omega"]
        + parameters["alpha[1]"] * observed_return**2
        + parameters["beta[1]"] * previous_variance
    )


def lower_quantile(variance, alpha, nu=None):
    if not np.isfinite(variance) or variance <= 0 or not 0 < alpha < 1:
        raise ValueError("invalid variance or quantile level")
    if nu is None:
        z = norm.ppf(alpha)
    else:
        if not np.isfinite(nu) or nu <= 2:
            raise ValueError("Student-t nu must exceed two")
        z = t.ppf(alpha, nu) * np.sqrt((nu - 2) / nu)
    return float(np.sqrt(variance) * z)
