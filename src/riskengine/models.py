"""Risk models that forecast Value-at-Risk (VaR) and Expected Shortfall (ES).

Every model returns the same format, so models can be swapped and compared:

    pd.DataFrame
        index   : the day t for which the forecast is made
        columns : "VaR", "ES"   (in currency units for a position of value V)

The forecast for day t may only use returns up to and including day t-1.
This is what makes the backtest a genuine out-of-sample test (no look-ahead bias).

Loss convention: L = V * (1 - e^X) with X the next day's log-return (see returns.py).

Models
------
gaussian_var_es     rolling normal distribution (baseline)
ewma_var_es         RiskMetrics exponentially weighted volatility, normal innovations
historical_var_es   historical simulation on the last `window` returns
garch_var_es        GARCH(1,1) with normal or Student-t innovations
fhs_var_es          filtered historical simulation (GARCH volatility x empirical residuals)
garch_evt_var_es    GARCH(1,1) + generalised Pareto tail for the residuals (McNeil & Frey, 2000)
"""

import numpy as np
import pandas as pd
from scipy.stats import genpareto, norm, t as student_t

from riskengine.garch import RollingGarch

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _gaussian_loss_var_es(mu, sigma, alpha: float, position_value: float):
    """Exact VaR/ES of L = V(1 - e^X) for X ~ N(mu, sigma^2) (works on arrays).

    VaR = V (1 - exp(mu - sigma z)),  ES = V (1 - exp(mu + sigma^2/2) Phi(-z - sigma) / (1 - alpha))
    with z = Phi^{-1}(alpha). The ES uses E[e^X ; X <= q] = exp(mu + sigma^2/2) Phi((q - mu)/sigma - sigma).
    """
    z = norm.ppf(alpha)
    var = position_value * (1.0 - np.exp(mu - sigma * z))
    es = position_value * (1.0 - np.exp(mu + 0.5 * sigma**2) * norm.cdf(-z - sigma) / (1.0 - alpha))
    return var, es


def _empirical_var_es(loss_samples: np.ndarray, alpha: float):
    """Empirical VaR and ES from loss samples along the last axis.

    VaR is the empirical alpha-quantile ("inverted cdf", i.e. an observed loss).
    ES is the mean of the [n(1 - alpha)] + 1 largest losses, as in the lecture.
    """
    n = loss_samples.shape[-1]
    k = int(np.floor(n * (1.0 - alpha))) + 1
    sorted_losses = np.sort(loss_samples, axis=-1)[..., ::-1]  # descending
    var = sorted_losses[..., k - 1]
    es = sorted_losses[..., :k].mean(axis=-1)
    return var, es


def _frame(index, var, es) -> pd.DataFrame:
    return pd.DataFrame({"VaR": var, "ES": es}, index=index).dropna()


# --------------------------------------------------------------------------------------
# Unconditional / simple models
# --------------------------------------------------------------------------------------


def gaussian_var_es(
    returns: pd.Series, alpha: float = 0.99, window: int = 252, position_value: float = 1.0
) -> pd.DataFrame:
    """Rolling Gaussian VaR/ES: X ~ N(mu, sigma^2), estimated on the last `window` days."""
    mu = returns.rolling(window, min_periods=window).mean()
    sigma = returns.rolling(window, min_periods=window).std(ddof=1)
    # Shift by one day: the estimate from data up to t-1 is the forecast for day t.
    mu, sigma = mu.shift(1), sigma.shift(1)
    var, es = _gaussian_loss_var_es(mu, sigma, alpha, position_value)
    return _frame(returns.index, var, es)


def ewma_var_es(
    returns: pd.Series,
    alpha: float = 0.99,
    lam: float = 0.94,
    window: int = 252,
    position_value: float = 1.0,
) -> pd.DataFrame:
    """RiskMetrics EWMA volatility with normal returns and zero mean.

    sigma_t^2 = lam * sigma_{t-1}^2 + (1 - lam) * X_{t-1}^2, lam = 0.94 for daily data.
    The recursion starts with the sample variance of the first `window` days, and the
    first forecast is made for day `window`.
    """
    x = returns.to_numpy()
    sigma2 = np.full(x.size, np.nan)
    sigma2[window] = np.var(x[:window], ddof=1)  # uses only days 0 .. window-1
    for t in range(window + 1, x.size):
        sigma2[t] = lam * sigma2[t - 1] + (1.0 - lam) * x[t - 1] ** 2
    var, es = _gaussian_loss_var_es(0.0, np.sqrt(sigma2), alpha, position_value)
    return _frame(returns.index, var, es)


def historical_var_es(
    returns: pd.Series, alpha: float = 0.99, window: int = 252, position_value: float = 1.0
) -> pd.DataFrame:
    """Historical simulation: the last `window` returns are the scenarios for tomorrow."""
    x = returns.to_numpy()
    var = np.full(x.size, np.nan)
    es = np.full(x.size, np.nan)
    for t in range(window, x.size):
        scenario_losses = position_value * (1.0 - np.exp(x[t - window:t]))  # days t-window .. t-1
        var[t], es[t] = _empirical_var_es(scenario_losses, alpha)
    return _frame(returns.index, var, es)


# --------------------------------------------------------------------------------------
# GARCH-based models (all built on the output of garch.rolling_garch)
# --------------------------------------------------------------------------------------


def garch_var_es(rg: RollingGarch, alpha: float = 0.99, position_value: float = 1.0) -> pd.DataFrame:
    """GARCH(1,1) VaR/ES with the innovation distribution used in the estimation.

    Normal innovations: exact closed form. Student-t innovations: the VaR is exact;
    the ES maps the residual ES through the loss operator, i.e. V(1 - exp(mu - sigma ES_Z)),
    which is a (slightly conservative) approximation that is negligible for daily returns.
    """
    f = rg.forecast
    mu, sigma = f["mu"].to_numpy(), f["sigma"].to_numpy()
    if rg.params[0].nu is None:
        var, es = _gaussian_loss_var_es(mu, sigma, alpha, position_value)
        return _frame(f.index, var, es)

    # Standardised Student-t: quantile and ES of -Z, per estimation block (nu differs per block)
    nu = np.array([rg.params[k].nu for k in f["block"]])
    scale = np.sqrt((nu - 2.0) / nu)                    # makes the variance equal to 1
    q = student_t.ppf(alpha, nu)
    var_z = q * scale
    es_z = student_t.pdf(q, nu) / (1.0 - alpha) * (nu + q**2) / (nu - 1.0) * scale
    var = position_value * (1.0 - np.exp(mu - sigma * var_z))
    es = position_value * (1.0 - np.exp(mu - sigma * es_z))
    return _frame(f.index, var, es)


def fhs_var_es(rg: RollingGarch, alpha: float = 0.99, position_value: float = 1.0) -> pd.DataFrame:
    """Filtered historical simulation.

    Scenarios for tomorrow: X_i = mu + sigma_t * Z_i, where Z_i are the standardised
    GARCH residuals of the estimation window. This combines the fast reaction of GARCH
    with the empirical (fat-tailed, skewed) residual distribution.
    """
    f = rg.forecast
    var = np.empty(len(f))
    es = np.empty(len(f))
    for k, block in f.groupby("block", sort=False):
        z = rg.residuals[k]
        rows = f.index.get_indexer(block.index)
        x = block["mu"].to_numpy()[:, None] + block["sigma"].to_numpy()[:, None] * z[None, :]
        var[rows], es[rows] = _empirical_var_es(position_value * (1.0 - np.exp(x)), alpha)
    return _frame(f.index, var, es)


def gpd_tail(residuals: np.ndarray, threshold_quantile: float = 0.90) -> tuple[float, float, float, float]:
    """Fit a generalised Pareto distribution to the left tail of the residuals.

    Works on Y = -Z (large Y = large loss). Returns (u, xi, beta, p_u): threshold u,
    shape xi, scale beta and the share p_u = N_u / n of observations above u.
    """
    y = -residuals
    u = float(np.quantile(y, threshold_quantile))
    excess = y[y > u] - u
    xi, _, beta = genpareto.fit(excess, floc=0.0)
    return u, float(xi), float(beta), excess.size / y.size


def gpd_var_es(alpha: float, u: float, xi: float, beta: float, p_u: float) -> tuple[float, float]:
    """VaR and ES of Y at level alpha from the POT tail estimator (requires 1 - alpha < p_u)."""
    var_y = u + beta / xi * (((1.0 - alpha) / p_u) ** (-xi) - 1.0)
    es_y = var_y / (1.0 - xi) + (beta - xi * u) / (1.0 - xi)
    return var_y, es_y


def garch_evt_var_es(
    rg: RollingGarch, alpha: float = 0.99, position_value: float = 1.0, threshold_quantile: float = 0.90
) -> pd.DataFrame:
    """GARCH-EVT (McNeil & Frey, 2000): GARCH volatility, GPD tail for the residuals.

    The GPD is re-fitted on the residuals of every estimation window, so the whole
    model stays out of sample. VaR is exact; ES uses the same mapping as garch_var_es.
    """
    f = rg.forecast
    var_z = np.empty(len(rg.residuals))
    es_z = np.empty(len(rg.residuals))
    for k, z in enumerate(rg.residuals):
        var_z[k], es_z[k] = gpd_var_es(alpha, *gpd_tail(z, threshold_quantile))
    blocks = f["block"].to_numpy()
    mu, sigma = f["mu"].to_numpy(), f["sigma"].to_numpy()
    var = position_value * (1.0 - np.exp(mu - sigma * var_z[blocks]))
    es = position_value * (1.0 - np.exp(mu - sigma * es_z[blocks]))
    return _frame(f.index, var, es)


# --------------------------------------------------------------------------------------
# Market-implied model: the option market's own volatility forecast
# --------------------------------------------------------------------------------------


def implied_vol_var_es(
    returns: pd.Series, vix: pd.Series, alpha: float = 0.99, position_value: float = 1.0
) -> pd.DataFrame:
    """VaR/ES from the VIX: normal returns with the volatility the option market expects.

    The VIX is the 30-day implied volatility of S&P 500 options in % per year. It is a
    risk-neutral (Q) forecast: it is read off option prices instead of being estimated from
    past returns (P). Daily volatility for day t: sigma_t = VIX_{t-1} / 100 / sqrt(252),
    i.e. the VIX at the previous close - known before day t starts. Mean return 0.

    Because the VIX contains the variance risk premium (option buyers pay for protection),
    this model is expected to be conservative: its VaR is usually too high in calm periods.
    """
    vix_prev = vix.reindex(returns.index).ffill().shift(1)          # VIX of the previous trading day
    sigma = vix_prev / 100 / np.sqrt(252)
    var, es = _gaussian_loss_var_es(0.0, sigma, alpha, position_value)
    return _frame(returns.index, var, es)
