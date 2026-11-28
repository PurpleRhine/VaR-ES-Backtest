import numpy as np
import pandas as pd

from riskengine.backtest import exceedances, kupiec_test


def test_exceedances_are_aligned_by_date():
    idx = pd.date_range("2024-01-01", periods=4)
    loss = pd.Series([1.0, 5.0, 2.0, 9.0], index=idx)
    var = pd.Series([3.0, 3.0, 3.0], index=idx[1:])  # no forecast for the first day
    exc = exceedances(loss, var)
    assert exc.index.tolist() == idx[1:].tolist()
    assert exc.tolist() == [True, False, True]


def test_kupiec_accepts_correct_rate_and_rejects_double_rate():
    rng = np.random.default_rng(0)
    n, alpha = 5000, 0.99
    good = pd.Series(rng.random(n) < 0.01)
    bad = pd.Series(rng.random(n) < 0.02)
    assert kupiec_test(good, alpha)["p_value_kupiec"] > 0.05
    assert kupiec_test(bad, alpha)["p_value_kupiec"] < 0.01
    assert kupiec_test(bad, alpha)["p_value_binomial"] < 0.01


def test_kupiec_handles_zero_exceedances():
    res = kupiec_test(pd.Series([False] * 1000), 0.99)
    assert res["exceedances"] == 0
    assert 0.0 <= res["p_value_kupiec"] <= 1.0
