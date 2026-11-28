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


def christoffersen_test(exceed: pd.Series) -> dict:
    """Christoffersen (1998) test of independence of VaR exceedances.

    A good VaR model produces exceedances that do not cluster: the probability of an
    exceedance tomorrow must not depend on whether there was one today. The test compares
    a Markov chain with transition probabilities pi01 = P(hit | no hit yesterday) and
    pi11 = P(hit | hit yesterday) against the restricted model pi01 = pi11.
    LR_ind ~ chi^2(1) under the null of independence.
    """
    x = exceed.to_numpy().astype(int)
    prev, curr = x[:-1], x[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    def _ll(n_stay: int, n_move: int, prob: float) -> float:
        # log-likelihood of n_move "1"-transitions with probability prob (0*log0 := 0)
        out = 0.0
        if n_move > 0:
            out += n_move * np.log(prob)
        if n_stay > 0:
            out += n_stay * np.log(1.0 - prob)
        return out

    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll_restricted = _ll(n00 + n10, n01 + n11, pi)
    ll_markov = _ll(n00, n01, pi01) + _ll(n10, n11, pi11)
    lr_ind = max(0.0, -2.0 * (ll_restricted - ll_markov))
    return {
        "pi01": pi01,
        "pi11": pi11,
        "lr_ind": lr_ind,
        "p_value_independence": float(chi2.sf(lr_ind, df=1)),
    }


def acerbi_szekely_z2(losses: pd.Series, forecasts: pd.DataFrame, alpha: float) -> float:
    """Acerbi & Szekely (2014) test statistic Z2 for Expected Shortfall.

        Z2 = 1 - 1 / (T (1 - alpha)) * sum_t  L_t * 1{L_t > VaR_t} / ES_t

    Z2 has expectation 0 if VaR and ES are correct. Negative values mean that the
    tail risk is underestimated. Acerbi & Szekely report that the critical values are
    very stable across distributions: about -0.70 at the 5% significance level and
    about -1.8 at 0.01%. A model with Z2 < -0.70 is therefore rejected (approximately).
    """
    df = pd.concat([losses.rename("L"), forecasts[["VaR", "ES"]]], axis=1, join="inner")
    hit = (df["L"] > df["VaR"]).astype(float)
    return float(1.0 - (df["L"] * hit / df["ES"]).sum() / (len(df) * (1.0 - alpha)))


AS_Z2_CRITICAL_5PCT = -0.70


def basel_traffic_light(exceed: pd.Series, window: int = 250) -> dict:
    """Basel traffic light for a 99% VaR: exceedances in rolling 250-day windows.

    Zones (Basel Committee, 1996): green 0-4, yellow 5-9, red 10 or more exceedances.
    Returns the share of all 250-day windows that fall into each zone and the zone of
    the most recent window.
    """
    counts = exceed.astype(int).rolling(window).sum().dropna()
    zone = pd.cut(counts, bins=[-1, 4, 9, np.inf], labels=["green", "yellow", "red"])
    shares = zone.value_counts(normalize=True).reindex(["green", "yellow", "red"]).fillna(0.0)
    return {
        "share_green": float(shares["green"]),
        "share_yellow": float(shares["yellow"]),
        "share_red": float(shares["red"]),
        "latest_zone": str(zone.iloc[-1]),
    }


def evaluate(losses: pd.Series, forecasts: pd.DataFrame, alpha: float) -> dict:
    """Run all backtests for one model and one confidence level."""
    exc = exceedances(losses, forecasts["VaR"])
    out = {**kupiec_test(exc, alpha), **christoffersen_test(exc)}
    out["z2_es"] = acerbi_szekely_z2(losses, forecasts, alpha)
    out["es_rejected"] = out["z2_es"] < AS_Z2_CRITICAL_5PCT
    # Pass = coverage, independence and ES test all fine at the 5% level
    out["pass"] = (
        out["p_value_kupiec"] >= 0.05
        and out["p_value_independence"] >= 0.05
        and not out["es_rejected"]
    )
    return out
