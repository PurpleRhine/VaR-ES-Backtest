"""Black-Scholes pricing, Greeks and VaR methods for an option position.

Risk factors (as in the lecture): Z_t = (log S_t, sigma_t), i.e. the log index level and
the implied volatility. Their daily changes are X_t = (log S_t - log S_{t-1}, sigma_t - sigma_{t-1}).

VaR methods for the loss of an option position over one day, from the simplest to the exact one:

    delta_normal       L ~ -(Theta dt + Delta S x1)                      variance-covariance (normal)
    delta_vega_normal  L ~ -(Theta dt + Delta S x1 + Vega x2)            variance-covariance (normal)
    delta_gamma_vega   L ~ -(Theta dt + Delta S x1 + 1/2 Gamma S^2 x1^2 + Vega x2)
                                                                          historical simulation
    full_revaluation   L = -(C(S e^{x1}, sigma + x2, T - dt) - C)        historical simulation

The first two are linear in the risk factors (the "linearised loss" of the lecture).
"""

import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def bs_call(S, K, T, r, sigma):
    """Black-Scholes price of a European call. T in years; at T <= 0 the payoff is returned."""
    S, T, sigma = np.asarray(S, float), np.asarray(T, float), np.asarray(sigma, float)
    payoff = np.maximum(S - K, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, d2 = _d1_d2(S, K, np.maximum(T, 1e-12), r, sigma)
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return np.where(T <= 1e-10, payoff, price)


def bs_call_greeks(S: float, K: float, T: float, r: float, sigma: float) -> dict:
    """Delta, Gamma, Vega (per 1.00 vol) and Theta (per year) of a European call (T > 0)."""
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    pdf = norm.pdf(d1)
    return {
        "delta": norm.cdf(d1),
        "gamma": pdf / (S * sigma * np.sqrt(T)),
        "vega": S * pdf * np.sqrt(T),
        "theta": -S * pdf * sigma / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2),
    }


def _empirical_var(loss_samples: np.ndarray, alpha: float) -> float:
    n = loss_samples.size
    k = int(np.floor(n * (1.0 - alpha))) + 1
    return float(np.sort(loss_samples)[::-1][k - 1])


def option_var(
    method: str,
    alpha: float,
    n_options: float,
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    factor_changes: np.ndarray,
    dt: float = 1 / 252,
) -> float:
    """One-day VaR of a long position of `n_options` calls with one of the four methods.

    factor_changes : array of shape (m, 2) with historical risk-factor changes
                     (d log S, d sigma) of the estimation window (data before today).
    """
    x1, x2 = factor_changes[:, 0], factor_changes[:, 1]
    g = bs_call_greeks(S, K, T, r, sigma)

    if method in ("delta_normal", "delta_vega_normal"):
        # Linearised loss L = c + w' X with X ~ N(mu, Sigma)  ->  VaR = c + w'mu + sqrt(w'Sigma w) z
        w = -n_options * np.array([g["delta"] * S, g["vega"] if method == "delta_vega_normal" else 0.0])
        c = -n_options * g["theta"] * dt
        mu = factor_changes.mean(axis=0)
        cov = np.cov(factor_changes, rowvar=False)
        return float(c + w @ mu + np.sqrt(w @ cov @ w) * norm.ppf(alpha))

    if method == "delta_gamma_vega":
        pnl = g["theta"] * dt + g["delta"] * S * x1 + 0.5 * g["gamma"] * S**2 * x1**2 + g["vega"] * x2
        return _empirical_var(-n_options * pnl, alpha)

    if method == "full_revaluation":
        new_sigma = np.maximum(sigma + x2, 0.01)  # implied vol cannot become negative
        value_now = bs_call(S, K, T, r, sigma)
        value_next = bs_call(S * np.exp(x1), K, T - dt, r, new_sigma)
        return _empirical_var(-n_options * (value_next - value_now), alpha)

    raise ValueError(f"unknown method {method!r}")


OPTION_VAR_METHODS = ["delta_normal", "delta_vega_normal", "delta_gamma_vega", "full_revaluation"]
