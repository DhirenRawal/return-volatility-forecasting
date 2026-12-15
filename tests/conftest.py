import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def series():
    return pd.Series(
        np.random.default_rng(81).normal(0, 1, 700), index=pd.bdate_range("2010-01-01", periods=700)
    )


@pytest.fixture
def config():
    return {
        "minimum_train": 100,
        "refit_every": 21,
        "rolling_sessions": 63,
        "ewma_lambda": 0.94,
        "ar_orders": [1, 5],
        "include_arma": False,
        "optimizer_maxiter": 500,
    }
