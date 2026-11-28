"""Compare all VaR/ES models out of sample on the S&P 500 and create the README figures.

Run from the project root:
    python scripts/run_model_comparison.py

Outputs
    results/backtest_summary.csv   all backtest statistics (model x confidence level)
    results/backtest_summary.md    the README tables
    figures/*.png                  comparison figures
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from riskengine import models
from riskengine.backtest import basel_traffic_light, evaluate, exceedances
from riskengine.data import download_prices, load_prices
from riskengine.garch import fit_garch, garch_variance, rolling_garch
from riskengine.plotting import (
    MODEL_COLORS, plot_backtest_heatmap, plot_basel, plot_crisis_zoom, plot_qq, plot_tail_fit,
    plot_volatility, set_style,
)
from riskengine.returns import log_returns, loss_from_returns

TICKER = "^GSPC"
POSITION_VALUE = 1_000_000
ALPHAS = [0.95, 0.975, 0.99]
GARCH_WINDOW = 1000   # ~4 years of data for each GARCH estimation
REFIT_EVERY = 21      # re-estimate the GARCH parameters every month
ROOT = Path(__file__).resolve().parents[1]
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"


def all_forecasts(returns: pd.Series, alpha: float, rg_normal, rg_t, vix) -> dict[str, pd.DataFrame]:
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
        "VIX-implied": models.implied_vol_var_es(returns, vix, alpha, v),
    }


def main() -> None:
    try:
        prices = load_prices(TICKER)
    except FileNotFoundError:
        prices = download_prices(TICKER)
    returns = log_returns(prices)
    losses = loss_from_returns(returns, POSITION_VALUE)
    try:
        vix = load_prices("^VIX")          # 30-day implied volatility of S&P 500 options (%)
    except FileNotFoundError:
        vix = download_prices("^VIX")

    print("Estimating rolling GARCH models (this takes about a minute) ...")
    rg_normal = rolling_garch(returns, "normal", GARCH_WINDOW, REFIT_EVERY)
    rg_t = rolling_garch(returns, "t", GARCH_WINDOW, REFIT_EVERY)

    # Evaluate every model on the same days: from the first GARCH forecast onwards
    start = rg_normal.forecast.index[0]
    rows, basel_rows, fc99 = [], {}, {}
    for alpha in ALPHAS:
        for name, f in all_forecasts(returns, alpha, rg_normal, rg_t, vix).items():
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
    implied_vs_realised_volatility(returns, vix, rg_normal)
    rolling_exceedance_rate(losses, fc99)
    crash_day_forecasts(returns, losses, vix, rg_normal)
    print(f"\nFigures saved to {FIGURES}")


# ======================================================================================
# Implied (option market, Q) vs. forecast (GARCH, P) vs. realised volatility
# ======================================================================================
def implied_vs_realised_volatility(returns, vix, rg_normal):
    set_style()
    garch_vol = 100 * np.sqrt(252) * rg_normal.forecast["sigma"]
    # Realised volatility of the NEXT 21 trading days (only for comparison, not a forecast)
    realised = 100 * np.sqrt(252) * returns.rolling(21).std().shift(-21)
    vix_ = vix.reindex(garch_vol.index).ffill()
    realised = realised.reindex(garch_vol.index)
    premium = (vix_ - realised).dropna()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(realised.index, realised, color="#9aa5b1", lw=0.8, label="Realised volatility, next 21 days")
    ax1.plot(garch_vol.index, garch_vol, color=MODEL_COLORS["GARCH-normal"], lw=1, label="GARCH forecast (from past returns, P)")
    ax1.plot(vix_.index, vix_, color=MODEL_COLORS["VIX-implied"], lw=1, label="VIX (from option prices, Q)")
    ax1.set_ylabel("Volatility, % p.a.")
    ax1.set_ylim(0, 90)
    ax1.legend(loc="upper right")
    ax1.set_title("Two forecasts of the same volatility: the option market vs. a time-series model")
    ax2.fill_between(premium.index, premium.clip(lower=0), color=MODEL_COLORS["VIX-implied"], alpha=0.5, lw=0,
                     label=f"VIX above realised ({100 * (premium > 0).mean():.0f}% of days)")
    ax2.fill_between(premium.index, premium.clip(upper=0), color="#1f5f99", alpha=0.6, lw=0,
                     label="VIX below realised (crash periods)")
    ax2.axhline(0, color="black", lw=0.6)
    ax2.set_ylabel("VIX - realised, vol pts")
    ax2.set_ylim(-40, 25)
    ax2.legend(loc="lower left", ncols=2, fontsize=9)
    ax2.set_xlim(premium.index[0], premium.index[-1])
    plt.tight_layout()
    plt.savefig(FIGURES / "implied_vs_realised_vol.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: the VIX is usually several points above the volatility that is realised
    # afterwards - the variance risk premium that option sellers earn (see the companion repo
    # derivatives-pricing). Only in the first days of a crash is realised volatility higher than
    # anyone expected. GARCH reacts to the same shocks, but only after they have happened.


# ======================================================================================
# When do the models fail? Rolling exceedance rate of the 99% VaR
# ======================================================================================
def rolling_exceedance_rate(losses, fc99):
    set_style()
    plt.figure(figsize=(11, 4.4))
    for name in ["Gaussian", "Historical sim.", "GARCH-EVT", "VIX-implied"]:
        hits = exceedances(losses, fc99[name]["VaR"]).astype(float)
        rate = 100 * hits.rolling(250).mean()
        plt.plot(rate.index, rate, lw=1.4, color=MODEL_COLORS[name], label=name)
    plt.axhline(1, color="black", ls="--", lw=1, label="Target 1%")
    plt.axhline(100 * 10 / 250, color="#c62828", ls=":", lw=1, label="Basel red zone (10 in 250 days)")
    plt.xlim(rate.dropna().index[0], rate.index[-1])
    plt.ylabel("Exceedances in the last 250 days, %")
    plt.title("Rolling one-year exceedance rate of the 99% VaR")
    plt.legend(ncols=3, fontsize=9, loc="upper left")
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIGURES / "rolling_exceedance_rate.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: the Gaussian and historical-simulation VaR breach the Basel red zone in every
    # crisis (2002, 2008, 2020, 2022) because they react slowly. GARCH-EVT and the VIX-implied model
    # stay close to the 1% target; the VIX model is too cautious in calm years.


# ======================================================================================
# What did each model expect on a crash day?
# ======================================================================================
def crash_day_forecasts(returns, losses, vix, rg_normal):
    set_style()
    v = POSITION_VALUE
    days = [pd.Timestamp("2008-10-15"), pd.Timestamp("2020-03-16")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, day in zip(axes, days):
        t = returns.index.get_loc(day)
        x_grid = np.linspace(-0.15, 0.15, 2000)                 # possible log-returns
        loss_grid = v * (1 - np.exp(x_grid))

        # Gaussian: last 252 returns
        past = returns.iloc[t - 252:t]
        pdf_gauss = norm.pdf(x_grid, past.mean(), past.std())
        # GARCH-normal: GARCH volatility forecast for this day
        mu, sigma = rg_normal.forecast.loc[day, "mu"], rg_normal.forecast.loc[day, "sigma"]
        pdf_garch = norm.pdf(x_grid, mu, sigma)
        # VIX-implied: VIX of the previous day
        sigma_vix = vix.reindex(returns.index).ffill().iloc[t - 1] / 100 / np.sqrt(252)
        pdf_vix = norm.pdf(x_grid, 0, sigma_vix)
        # Filtered historical simulation: GARCH volatility times past standardised residuals
        z = rg_normal.residuals[int(rg_normal.forecast.loc[day, "block"])]
        fhs_losses = v * (1 - np.exp(mu + sigma * z))

        for pdf, name in [(pdf_gauss, "Gaussian"), (pdf_garch, "GARCH-normal"), (pdf_vix, "VIX-implied")]:
            # density of the loss L = v (1 - e^x): change of variables dL = v e^x dx
            ax.plot(loss_grid / 1000, pdf / (v * np.exp(x_grid)) * 1000, color=MODEL_COLORS[name], lw=1.8, label=name)
        ax.hist(fhs_losses / 1000, bins=60, density=True, color=MODEL_COLORS["Filtered HS"], alpha=0.25,
                label="Filtered HS scenarios")
        ax.axvline(losses.loc[day] / 1000, color="black", lw=2, label=f"Realised loss: {losses.loc[day] / 1000:.0f}k")
        ax.set_xlim(-60, max(140, losses.loc[day] / 1000 + 10))
        ax.set_xlabel("Loss tomorrow, USD thousand (position 1m)")
        ax.set_title(f"Forecast loss distributions for {day:%d %b %Y}")
        ax.grid(alpha=0.5)
    axes[0].set_ylabel("Density")
    axes[0].legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(FIGURES / "crash_day_forecasts.png", dpi=200, bbox_inches="tight")
    plt.close()
    # Interpretation: on both crash days the Gaussian model (one year of history) still expects a
    # calm market - the realised loss lies many standard deviations out in its tail. GARCH and the
    # VIX have already widened the distribution after the first shocks, and the filtered scenarios
    # add a fat left tail; the realised loss is extreme for all of them, but no longer impossible.


if __name__ == "__main__":
    main()
