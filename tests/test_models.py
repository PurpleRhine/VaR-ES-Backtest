import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from riskengine.models import gaussian_var_es


def _normal_returns(n: int = 3000, mu: float = 0.0, sigma: float = 0.01, seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mu, sigma, n), index=pd.bdate_range("2000-01-03", periods=n))


def test_var_close_to_theory_for_normal_returns():
    sigma, alpha = 0.01, 0.99
    r = _normal_returns(sigma=sigma)
    f = gaussian_var_es(r, alpha=alpha, window=252)
    theory = 1.0 - np.exp(-sigma * norm.ppf(alpha))
    # Averaged over many forecasts, the estimation noise cancels out
    assert f["VaR"].mean() == pytest.approx(theory, rel=0.03)


def test_es_is_at_least_var():
    f = gaussian_var_es(_normal_returns(), alpha=0.975)
    assert (f["ES"] >= f["VaR"]).all()


def test_first_forecast_uses_exactly_the_previous_window():
    r = _normal_returns(n=400)
    window, alpha = 252, 0.95
    f = gaussian_var_es(r, alpha=alpha, window=window)
    # The first forecast is for day number `window` and uses days 0 .. window-1
    first_day = r.index[window]
    assert f.index[0] == first_day
    past = r.iloc[:window]
    expected = 1.0 - np.exp(past.mean() - past.std(ddof=1) * norm.ppf(alpha))
    assert f.loc[first_day, "VaR"] == pytest.approx(expected)


def test_no_look_ahead():
    # Changing a return on day k must not change any forecast for days <= k
    r = _normal_returns(n=600)
    k = 450
    shocked = r.copy()
    shocked.iloc[k] = -0.5  # a huge crash on day k
    f_orig = gaussian_var_es(r)
    f_shock = gaussian_var_es(shocked)
    until_k = f_orig.index <= r.index[k]
    pd.testing.assert_frame_equal(f_orig[until_k], f_shock[until_k])
    # ...but it must affect the forecast for the next day
    assert f_shock.loc[r.index[k + 1], "VaR"] > f_orig.loc[r.index[k + 1], "VaR"]
