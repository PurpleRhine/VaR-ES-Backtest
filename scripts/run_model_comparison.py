"""Compare all VaR/ES models out of sample on the S&P 500 and create the README figures.

Run from the project root:
    python scripts/run_model_comparison.py

Outputs
    results/backtest_summary.csv   all backtest statistics (model x confidence level)
    results/backtest_summary.md    the README tables
    figures/*.png                  comparison figures
"""

from pathlib import Path

import numpy as np
import pandas as pd

from riskengine import models
from riskengine.backtest import basel_traffic_light, evaluate, exceedances
from riskengine.data import download_prices, load_prices
from riskengine.garch import fit_garch, garch_variance, rolling_garch
from riskengine.plotting import (
    plot_backtest_heatmap, plot_basel, plot_crisis_zoom, plot_qq, plot_tail_fit, plot_volatility,
)
from riskengine.returns import log_returns, loss_from_returns

TICKER = "^GSPC"
POSITION_VALUE = 1_000_000
ALPHAS = [0.95, 0.975, 0.99]
GARCH_WINDOW = 1000   # ~4 years of data for each GARCH estimation
REFIT_EVERY = 21      # re-estimate the GARCH parameters every month
ROOT = Path(__file__).resolve().parents[1]
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"


def all_forecasts(returns: pd.Series, alpha: float, rg_normal, rg_t) -> dict[str, pd.DataFrame]:
    """Forecasts of every model for one confidence level."""
    v = POSITION_VALUE
    return {
        "Gaussian": models.gaussian_var_es(returns, alpha, position_value=v),
        "EWMA": models.ewma_var_es(returns, alpha, position_value=v),
        "Historical sim.": models.historical_var_es(returns, alpha, position_value=v),
        "GARCH-normal": models.garch_var_es(rg_normal, alpha, v),
        "GARCH-t": models.garch_var_es(rg_t, alpha, v),
        "Filtered HS": models.fhs_var_es(rg_normal, alpha, v),
        "GARCH-EVT": models.garch_evt_var_es(rg_normal, alpha, v),
    }


def main() -> None:
    try:
        prices = load_prices(TICKER)
    except FileNotFoundError:
        prices = download_prices(TICKER)
    returns = log_returns(prices)
    losses = loss_from_returns(returns, POSITION_VALUE)

    print("Estimating rolling GARCH models (this takes about a minute) ...")
    rg_normal = rolling_garch(returns, "normal", GARCH_WINDOW, REFIT_EVERY)
    rg_t = rolling_garch(returns, "t", GARCH_WINDOW, REFIT_EVERY)

    # Evaluate every model on the same days: from the first GARCH forecast onwards
    start = rg_normal.forecast.index[0]
    rows, basel_rows, fc99 = [], {}, {}
    for alpha in ALPHAS:
        for name, f in all_forecasts(returns, alpha, rg_normal, rg_t).items():
            f = f.loc[start:]
            rows.append({"model": name, "alpha": alpha, **evaluate(losses, f, alpha)})
            if alpha == 0.99:
                fc99[name] = f
                basel_rows[name] = basel_traffic_light(exceedances(losses, f["VaR"]))

    summary = pd.DataFrame(rows)
    basel = pd.DataFrame(basel_rows).T
    RESULTS.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / "backtest_summary.csv", index=False)

    # ---- Markdown tables for the README ------------------------------------------------
    s99 = summary[summary["alpha"] == 0.99].set_index("model")
    t99 = pd.DataFrame({
        "Exceedances": s99["exceedances"],
        "Rate": (100 * s99["rate"]).map("{:.2f} %".format),
        "Kupiec p": s99["p_value_kupiec"].map("{:.3g}".format),
        "Christoffersen p": s99["p_value_independence"].map("{:.3g}".format),
        "ES test Z2": s99["z2_es"].map("{:.2f}".format),
        "Basel red windows": (100 * basel["share_red"].astype(float)).map("{:.0f} %".format),
        "All tests passed": s99["pass"].map({True: "yes", False: "no"}),
    })
    md = [f"Evaluation period: {start.date()} to {returns.index[-1].date()} "
          f"({int(s99['n'].iloc[0])} daily forecasts), 99% VaR / ES\n", t99.to_markdown()]
    (RESULTS / "backtest_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))

    # ---- Figures --------------------------------------------------------------------
    plot_crisis_zoom(
        losses, {"Gaussian": fc99["Gaussian"], "GARCH-EVT": fc99["GARCH-EVT"]},
        [("Financial crisis 2008", "2008-08-01", "2009-06-30"),
         ("COVID-19 crash 2020", "2020-01-15", "2020-07-31")],
        FIGURES / "crisis_zoom_var99.png",
    )
    plot_backtest_heatmap(summary, FIGURES / "backtest_heatmap.png")
    plot_basel(basel[["share_green", "share_yellow", "share_red"]].astype(float),
               FIGURES / "basel_traffic_light.png")
    plot_volatility(rg_normal.forecast["sigma"], FIGURES / "garch_volatility.png")

    # Descriptive full-sample fit for the QQ and tail plots (not used for forecasting)
    p = fit_garch(returns.to_numpy(), "normal")
    eps = returns.to_numpy() - p.mu
    z = eps / np.sqrt(garch_variance(eps, p.omega, p.a, p.b, float(np.var(eps))))
    plot_qq(returns, pd.Series(z, index=returns.index), FIGURES / "qq_plots.png")
    plot_tail_fit(z, *models.gpd_tail(z), path=FIGURES / "tail_fit_evt.png")
    print(f"\nFigures saved to {FIGURES}")


if __name__ == "__main__":
    main()
