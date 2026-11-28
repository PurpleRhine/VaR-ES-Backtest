import numpy as np
import pandas as pd
import pytest

from riskengine.returns import log_returns, loss_from_returns, losses


def test_log_returns_known_values():
    prices = pd.Series([100.0, 110.0, 99.0], index=pd.date_range("2024-01-01", periods=3))
    r = log_returns(prices)
    # One price fewer than returns: the first day has no previous price
    assert len(r) == 2
    assert r.iloc[0] == pytest.approx(np.log(110 / 100))
    assert r.iloc[1] == pytest.approx(np.log(99 / 110))


def test_loss_operator_sign_and_size():
    # A 10% price drop on a position worth 100 is a loss of +10
    r = pd.Series([np.log(0.9), 0.0, np.log(1.05)])
    loss = loss_from_returns(r, position_value=100.0)
    assert loss.iloc[0] == pytest.approx(10.0)
    assert loss.iloc[1] == pytest.approx(0.0)
    assert loss.iloc[2] == pytest.approx(-5.0)  # gains are negative losses


def test_losses_from_prices_matches_price_changes():
    prices = pd.Series([100.0, 90.0, 99.0], index=pd.date_range("2024-01-01", periods=3))
    # With V equal to the previous price, the loss is simply -(S_t - S_{t-1})
    loss = losses(prices, position_value=1.0) * prices.shift(1).dropna()
    assert loss.tolist() == pytest.approx([10.0, -9.0])
