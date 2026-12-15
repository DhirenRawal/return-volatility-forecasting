import numpy as np
import pandas as pd
import pytest

from forecast_study.engine import forecast_asset
from forecast_study.workflow import select_models, validate_ledger


def run(series, config, count=25):
    return forecast_asset(
        series,
        config,
        str(series.index[600].date()),
        str(series.index[600 + count - 1].date()),
        "TEST",
        "test",
    )


@pytest.mark.parametrize("include_arma", [False, True])
def test_future_returns_do_not_change_forecasts(series, config, include_arma):
    config["include_arma"] = include_arma
    first, _ = run(series, config)
    changed = series.copy()
    changed.iloc[610:] *= 20
    second, _ = run(changed, config)
    columns = ["target", "model", "forecast", "q01", "q05"]
    pd.testing.assert_frame_equal(
        first.loc[first.target <= series.index[610], columns],
        second.loc[second.target <= series.index[610], columns],
    )


def test_daily_states_and_parameter_fit_dates(series, config):
    ledger, fits = run(series, config)
    validate_ledger(ledger)
    for row in ledger.loc[ledger.model == "ewma"].itertuples():
        history = series.loc[: row.origin].to_numpy()
        expected = np.mean(history[:63] ** 2)
        for observed in history[63:]:
            expected = 0.94 * expected + 0.06 * observed**2
        assert row.forecast == pytest.approx(expected)
    assert fits.fit_end.nunique() == 2
    assert (ledger.fit_end <= ledger.origin).all()
    assert (ledger.origin < ledger.target).all()
    assert ledger.groupby("model").size().nunique() == 1


def test_garch_fallback_is_visible_and_keeps_dates(series, config, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("forced optimizer failure")

    monkeypatch.setattr("forecast_study.engine.fit_garch", fail)
    ledger, fits = run(series, config, 5)
    wide = ledger.pivot(index="target", columns="model", values="forecast")
    np.testing.assert_allclose(wide.garch_normal, wide.ewma)
    assert ledger.loc[ledger.model.str.startswith("garch"), "status"].eq("fallback").all()
    assert fits.loc[fits.model.str.startswith("garch"), "error"].str.contains("forced").all()


def test_forecast_outcome_alignment(series, config):
    ledger, _ = run(series, config, 4)
    for row in ledger.itertuples():
        assert row.return_actual == series.loc[row.target]
        assert row.actual == pytest.approx(
            row.return_actual if row.family == "mean" else row.return_actual**2
        )


def test_selection_uses_validation_loss_and_excludes_failures():
    rows = []
    for family, models in [("mean", ["ar_1", "ar_5"]), ("variance", ["garch_normal", "garch_t"])]:
        for i, model in enumerate(models):
            for target in range(4):
                rows.append(
                    {
                        "family": family,
                        "model": model,
                        "actual": 1.0,
                        "forecast": 1.0 + 0.2 * i,
                        "status": "ok",
                    }
                )
    frame = pd.DataFrame(rows)
    winners, _ = select_models(frame)
    assert winners == {"mean": "ar_1", "variance": "garch_normal"}
    frame.loc[frame.model == "ar_1", "status"] = "fallback"
    assert select_models(frame)[0]["mean"] == "ar_5"


def test_ledger_rejects_future_fit(series, config):
    ledger, _ = run(series, config, 3)
    ledger.loc[0, "fit_end"] = ledger.target.max()
    with pytest.raises(ValueError, match="information"):
        validate_ledger(ledger)
