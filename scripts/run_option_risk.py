"""Option-book risk: how well do Greeks-based VaR approximations work for an option position?

Position: a long at-the-money call on the S&P 500 with one month (21 trading days) to
expiry, rolled into a new at-the-money call at every expiry. The number of calls is chosen
so that the underlying notional is USD 1m. The option is valued with Black-Scholes, using
the VIX as implied volatility (proxy: 30-day implied vol of the index) and the 13-week
T-bill yield as interest rate. Dividends are ignored.

For every day the 99% one-day VaR is forecast with four methods (see riskengine.options),
using the risk-factor changes of the previous 252 days, and backtested against the
realised loss of the position.

Run from the project root:
    python scripts/run_option_risk.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from riskengine.backtest import kupiec_test
from riskengine.data import download_prices, load_prices
from riskengine.options import OPTION_VAR_METHODS, bs_call, bs_call_greeks, option_var
from riskengine.plotting import plot_option_risk

ALPHA = 0.99
NOTIONAL = 1_000_000
DAYS_TO_EXPIRY = 21
WINDOW = 252
DT = 1 / 252
ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "delta_normal": "Delta-normal",
    "delta_vega_normal": "Delta-vega normal",
    "delta_gamma_vega": "Delta-gamma-vega (HS)",
    "full_revaluation": "Full revaluation (HS)",
    "full_revaluation_scaled": "Full revaluation, vol-scaled (HS)",
}


def _load(ticker: str) -> pd.Series:
    try:
        return load_prices(ticker)
    except FileNotFoundError:
        return download_prices(ticker)


def main() -> None:
    data = pd.concat(
        {"S": _load("^GSPC"), "vix": _load("^VIX"), "irx": _load("^IRX")}, axis=1, join="inner"
    ).dropna()
    S = data["S"].to_numpy()
    sigma = (data["vix"] / 100).to_numpy()
    r = (data["irx"] / 100).to_numpy()
    dates = data.index
    factors = np.column_stack([np.diff(np.log(S)), np.diff(sigma)])  # row i = change from day i to i+1

    rows = []
    t = WINDOW
    while t + 1 < len(S):
        # Buy a new at-the-money call at the close of day t
        K, expiry = S[t], t + DAYS_TO_EXPIRY
        n_opt = NOTIONAL / S[t]
        while t < expiry and t + 1 < len(S):
            T_now = (expiry - t) * DT
            T_next = T_now - DT
            window = factors[t - WINDOW:t]          # changes up to day t: known at the close of day t
            c_now = bs_call(S[t], K, T_now, r[t], sigma[t])
            c_next = bs_call(S[t + 1], K, T_next, r[t + 1], sigma[t + 1])
            loss = -n_opt * float(c_next - c_now)
            # Linearised (delta-vega) and quadratic approximations of the realised loss
            g = bs_call_greeks(S[t], K, T_now, r[t], sigma[t])
            x1, x2 = factors[t]
            lin = -n_opt * (g["theta"] * DT + g["delta"] * S[t] * x1 + g["vega"] * x2)
            quad = lin - n_opt * 0.5 * g["gamma"] * S[t] ** 2 * x1**2
            row = {"date": dates[t + 1], "days_to_expiry": expiry - t, "loss": loss,
                   "loss_linear": lin, "loss_quadratic": quad, "vix": 100 * sigma[t]}
            for m in OPTION_VAR_METHODS:
                row[m] = option_var(m, ALPHA, n_opt, S[t], K, T_now, r[t], sigma[t], window, DT)
            # Volatility-scaled historical scenarios (Hull & White, 1998): rescale each past
            # index move by today's implied vol relative to the implied vol on that day,
            # so that the scenarios reflect the current volatility regime.
            scaled = window.copy()
            scaled[:, 0] *= sigma[t] / sigma[t - WINDOW:t]
            row["full_revaluation_scaled"] = option_var(
                "full_revaluation", ALPHA, n_opt, S[t], K, T_now, r[t], sigma[t], scaled, DT)
            rows.append(row)
            t += 1

    res = pd.DataFrame(rows).set_index("date")

    # Backtests: whole sample and stress days (VIX above 30 at the time of the forecast)
    table = []
    for m in LABELS:
        for label, mask in [("all days", slice(None)), ("stress (VIX > 30)", res["vix"] > 30)]:
            sub = res.loc[mask]
            k = kupiec_test(sub["loss"] > sub[m], ALPHA)
            table.append({"Method": LABELS[m], "Sample": label, "Days": k["n"],
                          "Exceedance rate": f"{100 * k['rate']:.2f} %",
                          "Kupiec p": f"{k['p_value_kupiec']:.3g}"})
    table = pd.DataFrame(table)
    md = (f"Long 1-month ATM S&P 500 call, rolled monthly, notional USD 1m, 99% one-day VaR, "
          f"{res.index[0].date()} to {res.index[-1].date()}\n\n" + table.to_markdown(index=False))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "option_risk_summary.md").write_text(md + "\n", encoding="utf-8")
    print(md)

    plot_option_risk(res, LABELS, ALPHA, ROOT / "figures" / "option_risk.png")
    print(f"\nFigure saved to {ROOT / 'figures' / 'option_risk.png'}")


if __name__ == "__main__":
    main()
