"""Backtesting VaR forecasts.

A VaR forecast at level alpha is correct if the realised loss exceeds it on
a fraction of about (1 - alpha) of the days, e.g. on 1% of days for alpha = 0.99.
An "exceedance" (or "violation") is a day with L_t > VaR_t.
"""

import numpy as np
import pandas as pd
from scipy.stats import binom, chi2


def exceedances(losses: pd.Series, var: pd.Series) -> pd.Series:
    """Return a boolean Series that is True on days where the loss exceeds the VaR.

    Only days for which both a loss and a VaR forecast exist are kept.
    """
    # Align on the common dates, so that the loss of day t is compared with
    # the VaR forecast for day t.
    aligned = pd.concat([losses, var], axis=1, join="inner")
    aligned.columns = ["loss", "VaR"]
    return (aligned["loss"] > aligned["VaR"]).rename("exceedance")


def kupiec_test(exceed: pd.Series, alpha: float) -> dict:
    """Kupiec's proportion-of-failures (POF) test and the exact binomial test.

    Null hypothesis: exceedances occur with probability p = 1 - alpha.
    Under the null, the number of exceedances x out of n days is Bin(n, p).

    Returns a dict with
        n, exceedances, rate, expected_rate,
        p_value_kupiec   : likelihood-ratio test, LR ~ chi^2(1) under the null
        p_value_binomial : exact two-sided binomial test (as in the lecture)
    A small p-value (e.g. < 0.05) means the VaR model is rejected.
    """
    n = int(exceed.size)
    x = int(exceed.sum())
    p = 1.0 - alpha
    rate = x / n

    # Likelihood ratio: log-likelihood under the null minus under the
    # estimated rate. x*log(rate) is defined as 0 when x == 0 (limit).
    def _loglik(prob: float) -> float:
        ll = 0.0
        if x > 0:
            ll += x * np.log(prob)
        if n - x > 0:
            ll += (n - x) * np.log(1.0 - prob)
        return ll

    lr = -2.0 * (_loglik(p) - _loglik(rate)) if 0 < rate < 1 else -2.0 * _loglik(p)
    p_value_kupiec = float(chi2.sf(lr, df=1))

    # Exact two-sided binomial p-value: 2 * min(P(X <= x), P(X >= x)), capped at 1.
    dist = binom(n, p)
    p_value_binomial = float(min(1.0, 2.0 * min(dist.cdf(x), dist.sf(x - 1))))

    return {
        "n": n,
        "exceedances": x,
        "rate": rate,
        "expected_rate": p,
        "p_value_kupiec": p_value_kupiec,
        "p_value_binomial": p_value_binomial,
    }
