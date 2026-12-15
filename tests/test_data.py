import numpy as np
import pandas as pd
import pytest

from forecast_study.data import validate_prices


def prices():
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]),
            "ticker": "SPY",
            "close": 100.0,
            "adj_close": 99.0,
            "volume": 1000,
            "dividends": 0.0,
            "splits": 0.0,
        }
    )


def test_complete_calendar():
    assert len(validate_prices(prices(), ["SPY"], "2024-01-01", "2024-01-07")) == 4


@pytest.mark.parametrize("fault", ["gap", "duplicate", "zero", "missing"])
def test_bad_prices_rejected(fault):
    data = prices()
    if fault == "gap":
        data = data.drop(index=1)
    elif fault == "duplicate":
        data = pd.concat([data, data.iloc[:1]])
    elif fault == "zero":
        data.loc[0, "adj_close"] = 0
    else:
        data.loc[0, "close"] = np.nan
    with pytest.raises(ValueError):
        validate_prices(data, ["SPY"], "2024-01-01", "2024-01-07")
