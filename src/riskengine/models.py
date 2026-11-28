"""Risk models that forecast Value-at-Risk (VaR) and Expected Shortfall (ES).

Every model follows the same contract, so models can be swapped and compared:

    model(returns, alpha, window, position_value) -> pd.DataFrame
        index   : the day t for which the forecast is made
        columns : "VaR", "ES"

The forecast for day t may only use returns up to and including day t-1.
This is what makes the later backtest a genuine out-of-sample test
(no look-ahead bias).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def gaussian_var_es(
    returns: pd.Series,
    alpha: float = 0.99,
    window: int = 252,
    position_value: float = 1.0,
) -> pd.DataFrame:
    """Rolling Gaussian VaR/ES forecasts for the loss L = V * (1 - e^X).

    Model: the next log-return X is normally distributed, X ~ N(mu, sigma^2),
    with mu and sigma estimated from the previous `window` trading days
    (252 days = one trading year).

    Closed-form results for this loss (z = Phi^{-1}(alpha)):

        VaR_alpha = V * (1 - exp(mu - sigma * z))
        ES_alpha  = V * (1 - exp(mu + sigma^2 / 2) * Phi(-z - sigma) / (1 - alpha))

    The VaR follows because L is decreasing in X, so the alpha-quantile of L
    corresponds to the (1 - alpha)-quantile of X. The ES uses
    E[e^X ; X <= q] = exp(mu + sigma^2 / 2) * Phi((q - mu) / sigma - sigma).

    Parameters
    ----------
    returns        : daily log-returns.
    alpha          : confidence level, e.g. 0.99.
    window         : length of the rolling estimation window in trading days.
    position_value : market value V of the position.
    """
    # Rolling estimates over the last `window` days. min_periods=window means:
    # no estimate until a full window is available.
    mu = returns.rolling(window, min_periods=window).mean()
    sigma = returns.rolling(window, min_periods=window).std(ddof=1)

    # IMPORTANT: shift by one day. The estimate computed with data up to day t-1
    # becomes the forecast for day t. Without this shift, day t's own return
    # would be used to forecast day t (look-ahead bias).
    mu = mu.shift(1)
    sigma = sigma.shift(1)

    z = norm.ppf(alpha)
    var = position_value * (1.0 - np.exp(mu - sigma * z))
    es = position_value * (
        1.0 - np.exp(mu + 0.5 * sigma**2) * norm.cdf(-z - sigma) / (1.0 - alpha)
    )

    return pd.DataFrame({"VaR": var, "ES": es}).dropna()
