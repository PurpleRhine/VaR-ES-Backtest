"""GARCH(1,1) estimation by maximum likelihood and rolling out-of-sample filtering.

Model for the daily log-return X_t:

    X_t = mu + eps_t,   eps_t = sigma_t * Z_t,   Z_t iid with mean 0 and variance 1
    sigma_t^2 = omega + a * eps_{t-1}^2 + b * sigma_{t-1}^2

Z_t is either standard normal or a standardised Student-t (variance 1) with nu > 2
degrees of freedom. The condition a + b < 1 makes the variance mean-reverting.

Out-of-sample scheme used by `rolling_garch`:
every `refit_every` days the parameters are re-estimated on the previous `window`
days only. Between refits the parameters are kept fixed, while sigma_t is updated
every day with the newest return. The forecast for day t therefore only uses
returns up to day t-1.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln


@dataclass
class GarchParams:
    """Estimated GARCH(1,1) parameters."""

    mu: float
    omega: float
    a: float
    b: float
    nu: float | None = None  # degrees of freedom (Student-t only)

    @property
    def persistence(self) -> float:
        """a + b: how long volatility shocks last (close to 1 = very persistent)."""
        return self.a + self.b


def garch_variance(eps: np.ndarray, omega: float, a: float, b: float, sigma2_0: float) -> np.ndarray:
    """Run the GARCH recursion. Element i is the variance forecast for day i given days < i."""
    sigma2 = np.empty(eps.size)
    sigma2[0] = sigma2_0
    for i in range(1, eps.size):
        sigma2[i] = omega + a * eps[i - 1] ** 2 + b * sigma2[i - 1]
    return sigma2


def _neg_loglik(theta: np.ndarray, eps: np.ndarray, sigma2_0: float, dist: str) -> float:
    """Negative log-likelihood of the GARCH(1,1) model (constants included)."""
    omega, a, b = theta[:3]
    if a + b >= 0.9999:  # outside the stationary region -> reject this parameter set
        return 1e10
    sigma2 = garch_variance(eps, omega, a, b, sigma2_0)
    if dist == "normal":
        ll = -0.5 * (np.log(2 * np.pi) + np.log(sigma2) + eps**2 / sigma2)
    else:
        nu = theta[3]
        # log-density of a Student-t rescaled to variance sigma2
        ll = (
            gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
            - 0.5 * np.log(sigma2)
            - (nu + 1) / 2 * np.log1p(eps**2 / ((nu - 2) * sigma2))
        )
    return -float(np.sum(ll))


def fit_garch(returns: np.ndarray, dist: str = "normal") -> GarchParams:
    """Estimate GARCH(1,1) parameters by maximum likelihood.

    Parameters
    ----------
    returns : 1-d array of daily log-returns (the estimation window).
    dist    : "normal" or "t" for standardised Student-t innovations.
    """
    if dist not in ("normal", "t"):
        raise ValueError("dist must be 'normal' or 't'")
    mu = float(np.mean(returns))
    eps = np.asarray(returns) - mu
    var = float(np.var(eps))

    # Typical starting values for daily equity returns, omega chosen so that the
    # implied long-run variance omega / (1 - a - b) equals the sample variance.
    x0 = [var * 0.05, 0.08, 0.90]
    bounds = [(1e-12, 10 * var), (1e-6, 0.5), (0.0, 0.9999)]
    if dist == "t":
        x0.append(8.0)
        bounds.append((2.1, 100.0))

    res = minimize(_neg_loglik, x0, args=(eps, var, dist), method="L-BFGS-B", bounds=bounds)
    omega, a, b = res.x[:3]
    nu = float(res.x[3]) if dist == "t" else None
    return GarchParams(mu=mu, omega=float(omega), a=float(a), b=float(b), nu=nu)


@dataclass
class RollingGarch:
    """Result of `rolling_garch`.

    forecast  : DataFrame indexed by forecast day t with columns
                "mu", "sigma" and "block" (number of the estimation window used).
    residuals : list of 1-d arrays; residuals[k] are the standardised residuals
                Z of estimation window k (used by FHS and EVT).
    params    : list of GarchParams, one per estimation window.
    """

    forecast: pd.DataFrame
    residuals: list[np.ndarray]
    params: list[GarchParams]


def rolling_garch(
    returns: pd.Series, dist: str = "normal", window: int = 1000, refit_every: int = 21
) -> RollingGarch:
    """Out-of-sample GARCH(1,1) volatility forecasts with periodic re-estimation."""
    r = returns.to_numpy()
    n = r.size
    rows_mu, rows_sigma, rows_block, rows_idx = [], [], [], []
    residuals, params = [], []

    for k, start in enumerate(range(window, n, refit_every)):
        est = r[start - window:start]          # data strictly before the first forecast day
        p = fit_garch(est, dist)
        eps_est = est - p.mu
        sigma2_est = garch_variance(eps_est, p.omega, p.a, p.b, float(np.var(eps_est)))
        residuals.append(eps_est / np.sqrt(sigma2_est))
        params.append(p)

        # Continue the recursion into the forecast block with fixed parameters.
        sigma2_prev, eps_prev = sigma2_est[-1], eps_est[-1]
        for t in range(start, min(start + refit_every, n)):
            sigma2_t = p.omega + p.a * eps_prev**2 + p.b * sigma2_prev  # uses data up to t-1
            rows_idx.append(returns.index[t])
            rows_mu.append(p.mu)
            rows_sigma.append(np.sqrt(sigma2_t))
            rows_block.append(k)
            sigma2_prev, eps_prev = sigma2_t, r[t] - p.mu           # day t is now known

    forecast = pd.DataFrame(
        {"mu": rows_mu, "sigma": rows_sigma, "block": rows_block}, index=pd.Index(rows_idx)
    )
    forecast.index.name = returns.index.name
    return RollingGarch(forecast=forecast, residuals=residuals, params=params)
