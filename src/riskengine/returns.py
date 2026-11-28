"""Log-returns and losses (the loss operator).

Conventions used throughout the project
---------------------------------------
* X_t = log(S_t) - log(S_{t-1}) is the log-return realised on day t.
* We hold a position with a constant market value V at the start of every day
  (e.g. V = 1,000,000). The loss on day t is then given by the loss operator

      L_t = -(V * e^{X_t} - V) = V * (1 - e^{X_t})

  so positive numbers are losses and negative numbers are gains.
  Keeping V constant makes losses comparable across 25+ years, which is what
  we need for backtesting risk models.
"""

import numpy as np
import pandas as pd


def log_returns(prices: pd.Series) -> pd.Series:
    """Compute daily log-returns X_t = log(S_t) - log(S_{t-1}).

    The first day has no previous price, so it is dropped.
    The returned Series is indexed by the day on which the return is realised.
    """
    # np.log works element-wise on a Series; .diff() subtracts the previous value
    returns = np.log(prices).diff().dropna()
    returns.name = f"{prices.name}_logret" if prices.name is not None else "logret"
    return returns


def loss_from_returns(returns: pd.Series, position_value: float = 1.0) -> pd.Series:
    """Apply the loss operator L_t = V * (1 - exp(X_t)) to a series of log-returns.

    Parameters
    ----------
    returns        : daily log-returns X_t.
    position_value : market value V of the position at the start of each day.
    """
    losses = position_value * (1.0 - np.exp(returns))
    losses.name = "loss"
    return losses


def losses(prices: pd.Series, position_value: float = 1.0) -> pd.Series:
    """Daily losses of a position with constant value V, computed from prices."""
    return loss_from_returns(log_returns(prices), position_value)
