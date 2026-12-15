import json
import warnings

import numpy as np
import pandas as pd

from .models import fit_ar, fit_arma, fit_garch, lower_quantile, next_variance, predict_ar


def forecast_asset(series, config, start, end, ticker, phase):
    """Forecast from history prefixes; attach realized outcomes after forecasting."""
    if not isinstance(series.index, pd.DatetimeIndex) or not series.index.is_monotonic_increasing:
        raise ValueError("sorted date index required")
    if series.index.has_duplicates or not np.isfinite(series.to_numpy()).all():
        raise ValueError("duplicate dates or nonfinite returns")
    dates, values = series.index, series.to_numpy(dtype=float)
    target_indices = np.flatnonzero((dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end)))
    if not len(target_indices) or target_indices[0] < config["minimum_train"]:
        raise ValueError("empty forecast range or insufficient training history")
    if config["refit_every"] < 1 or not 0 < config["ewma_lambda"] < 1:
        raise ValueError("invalid refit cadence or EWMA lambda")
    window = config["rolling_sessions"]
    if window < 2 or target_indices[0] < window:
        raise ValueError("invalid variance window")
    # EWMA h[t] is the forecast for return t, based on returns ending at t-1.
    initial = float(np.mean(values[:window] ** 2))
    ewma = initial
    for j in range(window, target_indices[0]):
        ewma = config["ewma_lambda"] * ewma + (1 - config["ewma_lambda"]) * values[j] ** 2
    models = [f"ar_{p}" for p in config["ar_orders"]]
    if config["include_arma"]:
        models += ["arma_11"]
    models += ["garch_normal", "garch_t"]
    states, fit_dates, fit_sizes, failures = {}, {}, {}, {}
    rows, fits = [], []
    for counter, target in enumerate(target_indices):
        history, origin = values[:target], dates[target - 1]
        if counter % config["refit_every"] == 0:
            for model in models:
                captured = []
                try:
                    with warnings.catch_warnings(record=True) as captured:
                        warnings.simplefilter("always")
                        if model.startswith("ar_"):
                            state = fit_ar(history, int(model.split("_")[1]))
                            parameters = {"coefficients": state.tolist()}
                        elif model == "arma_11":
                            state = fit_arma(history, config["optimizer_maxiter"])
                            parameters = dict(zip(state.param_names, state.params.tolist()))
                        else:
                            parameters, h = fit_garch(
                                history, model.split("_")[1], config["optimizer_maxiter"]
                            )
                            state = {"parameters": parameters, "h": h}
                    states[model], failures[model] = state, ""
                    status = "ok"
                except (
                    ValueError,
                    RuntimeError,
                    np.linalg.LinAlgError,
                    FloatingPointError,
                ) as error:
                    states[model], failures[model], parameters = None, str(error), {}
                    status = "fallback"
                fit_dates[model], fit_sizes[model] = origin, len(history)
                fits.append(
                    {
                        "ticker": ticker,
                        "phase": phase,
                        "model": model,
                        "fit_end": origin,
                        "n_train": len(history),
                        "status": status,
                        "error": failures[model],
                        "warnings": " | ".join(str(w.message) for w in captured),
                        "parameters": json.dumps(parameters),
                    }
                )
        elif "arma_11" in states and states["arma_11"] is not None:
            states["arma_11"] = states["arma_11"].extend([history[-1]])

        mean_forecasts = {"zero": 0.0, "historical_mean": float(np.mean(history[5:]))}
        for model in [m for m in models if not m.startswith("garch")]:
            state = states[model]
            if state is None:
                value = 0.0
            elif model.startswith("ar_"):
                value = predict_ar(state, history)
            else:
                value = float(state.forecast(1)[0])
            if not np.isfinite(value):
                raise RuntimeError(f"nonfinite mean forecast: {ticker} {origin} {model}")
            mean_forecasts[model] = value
        variance_forecasts = {
            "historical": float(np.mean(history**2)),
            "rolling_63": float(np.mean(history[-window:] ** 2)),
            "ewma": ewma,
        }
        nus = {}
        for model in ["garch_normal", "garch_t"]:
            state = states[model]
            if state is None:
                variance_forecasts[model] = ewma
            else:
                h = next_variance(state["parameters"], state["h"], history[-1])
                if not np.isfinite(h) or h <= 0:
                    raise RuntimeError("nonpositive GARCH variance")
                variance_forecasts[model], state["h"] = h, h
                if model == "garch_t":
                    nus[model] = state["parameters"]["nu"]
        for family, forecasts in [("mean", mean_forecasts), ("variance", variance_forecasts)]:
            for model, value in forecasts.items():
                rows.append(
                    {
                        "ticker": ticker,
                        "phase": phase,
                        "family": family,
                        "model": model,
                        "origin": origin,
                        "target": dates[target],
                        "fit_end": fit_dates.get(model, origin),
                        "last_observation": origin,
                        "n_train": fit_sizes.get(model, len(history)),
                        "forecast": value,
                        "status": "fallback" if failures.get(model) else "ok",
                        "nu": nus.get(model, np.nan),
                        "q01": lower_quantile(value, 0.01, nus.get(model))
                        if family == "variance"
                        else np.nan,
                        "q05": lower_quantile(value, 0.05, nus.get(model))
                        if family == "variance"
                        else np.nan,
                    }
                )
        # values[target] is observed only at the next origin. This EWMA update
        # prepares the next forecast, without changing any current prediction.
        ewma = config["ewma_lambda"] * ewma + (1 - config["ewma_lambda"]) * values[target] ** 2
    ledger = pd.DataFrame(rows)
    ledger["return_actual"] = ledger.target.map(series)
    ledger["actual"] = np.where(
        ledger.family.eq("mean"), ledger.return_actual, ledger.return_actual**2
    )
    return ledger, pd.DataFrame(fits)
