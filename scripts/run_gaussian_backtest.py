"""Milestone 1: the full pipeline with the simplest model.

data -> log-returns -> losses -> rolling Gaussian VaR/ES -> backtest -> figure

Run from the project root:
    python scripts/run_gaussian_backtest.py
"""

from pathlib import Path

import pandas as pd

from riskengine.backtest import exceedances, kupiec_test
from riskengine.data import download_prices, load_prices
from riskengine.models import gaussian_var_es
from riskengine.plotting import plot_var_backtest
from riskengine.returns import log_returns, loss_from_returns

TICKER = "^GSPC"           # S&P 500 index
POSITION_VALUE = 1_000_000  # constant position size V (USD)
WINDOW = 252                # one trading year of history per forecast
ALPHAS = [0.95, 0.99]
FIGURES = Path(__file__).resolve().parents[1] / "figures"


def main() -> None:
    # Load local data if available, otherwise download it once
    try:
        prices = load_prices(TICKER)
    except FileNotFoundError:
        prices = download_prices(TICKER)

    returns = log_returns(prices)
    losses = loss_from_returns(returns, POSITION_VALUE)

    rows = []
    for alpha in ALPHAS:
        forecasts = gaussian_var_es(returns, alpha=alpha, window=WINDOW,
                                    position_value=POSITION_VALUE)
        exc = exceedances(losses, forecasts["VaR"])
        res = kupiec_test(exc, alpha)
        rows.append({"alpha": alpha, **res})

        if alpha == 0.99:
            plot_var_backtest(
                losses, forecasts, exc,
                title=f"S&P 500: rolling Gaussian 99% VaR/ES, {forecasts.index[0].year}"
                      f"-{forecasts.index[-1].year} (position USD 1m)",
                path=FIGURES / "gaussian_var_sp500.png",
            )

    table = pd.DataFrame(rows).set_index("alpha")
    table["rate"] = (100 * table["rate"]).round(2)
    table["expected_rate"] = (100 * table["expected_rate"]).round(2)
    print("\nGaussian VaR backtest (rates in %):")
    print(table.to_string(float_format=lambda v: f"{v:.3g}"))
    print(f"\nFigure saved to {FIGURES / 'gaussian_var_sp500.png'}")


if __name__ == "__main__":
    main()
