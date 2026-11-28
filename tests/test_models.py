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


# --- models added in milestone 2 ---------------------------------------------------------
from riskengine import models as m  # noqa: E402
from riskengine.garch import rolling_garch  # noqa: E402


def test_historical_var_matches_manual_quantile():
    r = _normal_returns(n=300)
    f = m.historical_var_es(r, alpha=0.95, window=252)
    day = r.index[252]
    losses = 1.0 - np.exp(r.iloc[:252].to_numpy())
    k = int(np.floor(252 * 0.05)) + 1          # 13th largest loss
    assert f.loc[day, "VaR"] == pytest.approx(np.sort(losses)[::-1][k - 1])
    assert f.loc[day, "ES"] == pytest.approx(np.sort(losses)[::-1][:k].mean())


def test_ewma_reacts_to_a_shock_on_the_next_day_only():
    r = _normal_returns(n=400)
    shocked = r.copy()
    shocked.iloc[300] = -0.08
    f0, f1 = m.ewma_var_es(r), m.ewma_var_es(shocked)
    assert f0.loc[r.index[300], "VaR"] == pytest.approx(f1.loc[r.index[300], "VaR"])
    assert f1.loc[r.index[301], "VaR"] > 2 * f0.loc[r.index[301], "VaR"]


def test_gpd_var_es_ordering():
    rng = np.random.default_rng(5)
    z = rng.standard_t(4, 5000) / np.sqrt(2)
    tail = m.gpd_tail(z, 0.90)
    v99, e99 = m.gpd_var_es(0.99, *tail)
    v95, _ = m.gpd_var_es(0.95, *tail)
    assert e99 > v99 > v95 > tail[0]          # ES > VaR, higher level -> higher VaR, above threshold


def test_all_garch_models_produce_sensible_forecasts():
    r = _normal_returns(n=1150, seed=2)
    rg = rolling_garch(r, window=1000, refit_every=50)
    for f in [m.garch_var_es(rg, 0.99), m.fhs_var_es(rg, 0.99), m.garch_evt_var_es(rg, 0.99)]:
        assert len(f) == 150
        assert (f["ES"] >= f["VaR"]).all() and (f["VaR"] > 0).all()


def test_vix_model_uses_previous_day_and_matches_normal_quantile():
    r = _normal_returns(n=50)
    vix = pd.Series(20.0, index=r.index)
    vix.iloc[30] = 80.0                                     # a VIX spike on day 30
    f = m.implied_vol_var_es(r, vix, alpha=0.99)
    sigma = 0.20 / np.sqrt(252)
    assert f.iloc[0]["VaR"] == pytest.approx(1 - np.exp(-sigma * norm.ppf(0.99)))
    # the spike on day 30 is only used for the forecast of day 31 (no look-ahead)
    assert f.loc[r.index[30], "VaR"] == pytest.approx(f.iloc[0]["VaR"])
    assert f.loc[r.index[31], "VaR"] > 3 * f.iloc[0]["VaR"]
