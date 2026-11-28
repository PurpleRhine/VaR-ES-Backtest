"""Shared plot style and standard plots, so all figures in the project look alike."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# One consistent colour per role, used in every figure of the project
COLORS = {
    "loss": "#9aa5b1",        # realised losses: muted grey
    "var": "#1f5f99",         # VaR forecast: blue
    "es": "#e08a1e",          # ES forecast: orange
    "exceedance": "#c62828",  # VaR exceedances: red
}


def set_style() -> None:
    """Apply the project-wide matplotlib style."""
    plt.rcParams.update(
        {
            "figure.figsize": (11, 4.5),
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )


def plot_var_backtest(
    losses: pd.Series,
    forecasts: pd.DataFrame,
    exceed: pd.Series,
    title: str,
    path: Path | None = None,
) -> plt.Figure:
    """Plot realised losses, VaR/ES forecasts and VaR exceedances over time.

    Parameters
    ----------
    losses    : realised daily losses.
    forecasts : DataFrame with columns "VaR" and (optionally) "ES".
    exceed    : boolean Series from backtest.exceedances().
    title     : figure title.
    path      : if given, the figure is saved there (e.g. figures/xyz.png).
    """
    set_style()
    fig, ax = plt.subplots()

    # Only plot the period for which forecasts exist
    losses = losses.loc[forecasts.index]

    ax.plot(losses.index, losses, color=COLORS["loss"], lw=0.5, label="Daily loss")
    ax.plot(forecasts.index, forecasts["VaR"], color=COLORS["var"], lw=1.2, label="VaR forecast")
    if "ES" in forecasts:
        ax.plot(forecasts.index, forecasts["ES"], color=COLORS["es"], lw=1.0, ls="--",
                label="ES forecast")

    hits = exceed[exceed].index
    ax.scatter(hits, losses.loc[hits], color=COLORS["exceedance"], s=10, zorder=3,
               label=f"VaR exceedances ({len(hits)})")

    ax.set_title(title)
    ax.set_xlim(forecasts.index[0], forecasts.index[-1])  # no empty space after the last date
    # Show the y-axis in thousands, e.g. 50000 -> "50k"
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_ylabel("Daily loss (positive = loss)")
    ax.legend(loc="upper left", ncols=4)
    fig.tight_layout()

    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------------------
# Model comparison plots
# ---------------------------------------------------------------------------------------

# Fixed colour per model, identical in every figure
MODEL_COLORS = {
    "Gaussian": "#9e9e9e",
    "EWMA": "#8d6e63",
    "Historical sim.": "#7e57c2",
    "GARCH-normal": "#26a69a",
    "GARCH-t": "#42a5f5",
    "Filtered HS": "#1f5f99",
    "GARCH-EVT": "#e08a1e",
    "VIX-implied": "#c62828",
}
STATUS_COLORS = {"pass": "#b7dfb9", "partial": "#ffe0a3", "fail": "#f4b4b0"}


def _thousands(ax) -> None:
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))


def plot_crisis_zoom(
    losses: pd.Series,
    forecasts: dict[str, pd.DataFrame],
    periods: list[tuple[str, str, str]],
    path: Path | None = None,
) -> plt.Figure:
    """Losses and 99% VaR of selected models during crisis periods, exceedances marked.

    forecasts : {model name: forecast DataFrame} (only a few models for readability)
    periods   : [(title, start date, end date), ...]
    """
    set_style()
    fig, axes = plt.subplots(1, len(periods), figsize=(12, 4.6), sharey=True)
    for ax, (title, start, end) in zip(axes, periods):
        loss = losses.loc[start:end]
        ax.bar(loss.index, loss.clip(lower=0), width=1.0, color=COLORS["loss"], label="Daily loss")
        for i, (name, f) in enumerate(forecasts.items()):
            v = f["VaR"].loc[start:end]
            ax.plot(v.index, v, color=MODEL_COLORS[name], lw=1.6, label=f"{name} 99% VaR")
            hits = v.index[loss.loc[v.index] > v]
            ax.scatter(hits, loss.loc[hits] + 2500 * (i + 1), marker="v", s=22,
                       color=MODEL_COLORS[name], zorder=3)
        ax.set_title(title)
        _thousands(ax)
        ax.tick_params(axis="x", rotation=30)
    # Common y-range that shows the highest loss and the highest VaR of all panels
    top = max(
        max(losses.loc[s:e].max(), *(f["VaR"].loc[s:e].max() for f in forecasts.values()))
        for _, s, e in periods
    )
    axes[0].set_ylim(0, 1.1 * top)
    axes[0].set_ylabel("Daily loss, USD (position 1m)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=len(labels), bbox_to_anchor=(0.5, 0.9))
    fig.suptitle("A static model reacts too slowly: Gaussian vs. GARCH-EVT 99% VaR in crises\n"
                 "(triangles = VaR exceedances of the model in the same colour)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save(fig, path)
    return fig


def plot_backtest_heatmap(summary: pd.DataFrame, path: Path | None = None) -> plt.Figure:
    """Model x confidence level grid: exceedance rate, coloured by backtest result.

    summary needs columns model, alpha, rate, p_value_kupiec, pass.
    green = passes coverage, independence and ES test; yellow = correct coverage but
    clustering or ES rejected; red = wrong number of exceedances (Kupiec rejected).
    """
    set_style()
    models = list(dict.fromkeys(summary["model"]))
    alphas = sorted(summary["alpha"].unique())
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(models) + 1.6))
    for i, model in enumerate(models):
        for j, a in enumerate(alphas):
            row = summary[(summary["model"] == model) & (summary["alpha"] == a)].iloc[0]
            if row["pass"]:
                status = "pass"
            elif row["p_value_kupiec"] >= 0.05:
                status = "partial"
            else:
                status = "fail"
            ax.add_patch(plt.Rectangle((j, i), 1, 1, color=STATUS_COLORS[status], ec="white", lw=2))
            ax.text(j + 0.5, i + 0.5, f"{100 * row['rate']:.2f}%", ha="center", va="center",
                    fontsize=11, fontweight="bold" if status == "pass" else "normal")
    ax.set_xlim(0, len(alphas))
    ax.set_ylim(len(models), 0)
    ax.set_xticks([j + 0.5 for j in range(len(alphas))],
                  [f"{100 * a:g}% VaR\n(target {100 * (1 - a):.1f}%)" for a in alphas])
    ax.set_yticks([i + 0.5 for i in range(len(models))], models)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Observed exceedance rate per model\n"
                 "green: all tests passed · yellow: right rate, but clustering or ES rejected · "
                 "red: wrong rate", fontsize=10.5)
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_qq(returns: pd.Series, residuals: pd.Series, path: Path | None = None) -> plt.Figure:
    """QQ plots against the normal distribution: raw returns vs. GARCH residuals."""
    from scipy.stats import norm

    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, data, title in [
        (axes[0], (returns - returns.mean()) / returns.std(), "Standardised daily returns"),
        (axes[1], residuals, "GARCH(1,1) standardised residuals"),
    ]:
        x = np.sort(data.to_numpy())
        p = (np.arange(1, x.size + 1) - 0.5) / x.size
        q = norm.ppf(p)
        ax.scatter(q, x, s=5, color=MODEL_COLORS["Filtered HS"], alpha=0.6)
        lim = max(abs(q).max(), 4)
        ax.plot([-lim, lim], [-lim, lim], color="black", lw=1, ls="--", label="Normal distribution")
        ax.set_title(title)
        ax.set_xlabel("Normal quantile")
    axes[0].set_ylabel("Sample quantile")
    axes[0].legend(loc="upper left")
    fig.suptitle("Fat tails: extreme days are far more extreme than the normal distribution allows",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_volatility(sigma: pd.Series, path: Path | None = None) -> plt.Figure:
    """Annualised GARCH volatility forecast over time."""
    set_style()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    vol = 100 * sigma * np.sqrt(252)
    ax.fill_between(vol.index, vol, color=MODEL_COLORS["GARCH-t"], alpha=0.35, lw=0)
    ax.plot(vol.index, vol, color=MODEL_COLORS["Filtered HS"], lw=0.8)
    for date, label in [("2008-10-15", "Financial crisis"), ("2020-03-16", "COVID-19"),
                        ("2022-06-15", "Inflation shock"), ("2002-07-24", "Dot-com bust")]:
        d = pd.Timestamp(date)
        if vol.index[0] <= d <= vol.index[-1]:
            ax.annotate(label, (d, vol.asof(d)), xytext=(0, 12), textcoords="offset points",
                        ha="left" if d.year < 2004 else "center", fontsize=9)
    ax.set_xlim(vol.index[0], vol.index[-1])
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Volatility, % p.a.")
    ax.set_title("Volatility clusters: out-of-sample GARCH(1,1) forecast for the S&P 500")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_tail_fit(residuals: np.ndarray, u: float, xi: float, beta: float, p_u: float,
                  path: Path | None = None) -> plt.Figure:
    """Left tail of the residuals on a log scale: empirical vs. normal vs. GPD fit."""
    from scipy.stats import norm

    set_style()
    y = np.sort(-residuals)[::-1]                    # largest losses first
    surv = np.arange(1, y.size + 1) / y.size         # empirical P(Y >= y)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.scatter(y, surv, s=8, color=COLORS["loss"], label="Empirical (residual losses)")
    grid = np.linspace(u, y.max() * 1.15, 200)
    ax.plot(grid, norm.sf(grid), color=MODEL_COLORS["GARCH-normal"], lw=1.6, label="Normal distribution")
    gpd = p_u * (1 + xi * (grid - u) / beta) ** (-1 / xi)
    ax.plot(grid, gpd, color=MODEL_COLORS["GARCH-EVT"], lw=2, label=f"GPD tail (xi = {xi:.2f})")
    ax.axvline(u, color="black", lw=0.8, ls=":", label="Threshold u (90% quantile)")
    ax.set_yscale("log")
    ax.set_xlim(left=u * 0.8)
    ax.set_ylim(bottom=0.3 / y.size, top=0.2)  # from below the smallest empirical probability
    ax.set_xlabel("Standardised loss Y = -Z")
    ax.set_ylabel("P(Y > y), log scale")
    ax.set_title("Extreme value theory fits the tail that the normal distribution misses")
    ax.legend(loc="lower left")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_basel(basel: pd.DataFrame, path: Path | None = None) -> plt.Figure:
    """Share of rolling 250-day windows in the Basel green / yellow / red zone (99% VaR)."""
    set_style()
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(basel) + 1.4))
    left = np.zeros(len(basel))
    for zone, color in [("green", "#66bb6a"), ("yellow", "#ffca28"), ("red", "#ef5350")]:
        share = 100 * basel[f"share_{zone}"].to_numpy()
        ax.barh(basel.index, share, left=left, color=color, label=zone)
        for i, s in enumerate(share):
            if s >= 6:
                ax.text(left[i] + s / 2, i, f"{s:.0f}%", ha="center", va="center", fontsize=9)
        left += share
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of rolling 250-day windows")
    ax.set_title("Basel traffic light for the 99% VaR")
    ax.legend(ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.45 if len(basel) < 5 else -0.25))
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, path)
    return fig


def _save(fig: plt.Figure, path: Path | None) -> None:
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, bbox_inches="tight")


def plot_option_risk(res: pd.DataFrame, labels: dict, alpha: float, path: Path | None = None) -> plt.Figure:
    """Left: approximation error of the Greeks by days to expiry. Right: exceedance rates."""
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})

    # Mean absolute error of the linear / quadratic loss approximation vs. the true loss
    err = pd.DataFrame({
        "Delta-vega (linear)": (res["loss_linear"] - res["loss"]).abs(),
        "Delta-gamma-vega (quadratic)": (res["loss_quadratic"] - res["loss"]).abs(),
        "days": res["days_to_expiry"],
    }).groupby("days").mean()
    ax1.plot(err.index, err["Delta-vega (linear)"], marker="o", ms=4,
             color=MODEL_COLORS["GARCH-normal"], label="Delta-vega (linear)")
    ax1.plot(err.index, err["Delta-gamma-vega (quadratic)"], marker="o", ms=4,
             color=MODEL_COLORS["Filtered HS"], label="Delta-gamma-vega (quadratic)")
    ax1.invert_xaxis()
    ax1.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax1.set_xlabel("Trading days to expiry")
    ax1.set_ylabel("Mean absolute error of the daily loss, USD")
    ax1.set_title("Greeks approximation breaks down near expiry")
    ax1.legend(loc="upper left")

    # Exceedance rate per method, all days vs. stress days
    methods = list(labels)
    stress = res["vix"] > 30
    rate_all = [100 * (res["loss"] > res[m]).mean() for m in methods]
    rate_stress = [100 * (res.loc[stress, "loss"] > res.loc[stress, m]).mean() for m in methods]
    y = np.arange(len(methods))
    ax2.barh(y - 0.2, rate_all, height=0.38, color=MODEL_COLORS["GARCH-t"], label="All days")
    ax2.barh(y + 0.2, rate_stress, height=0.38, color=MODEL_COLORS["GARCH-EVT"], label="Stress (VIX > 30)")
    ax2.axvline(100 * (1 - alpha), color="black", ls="--", lw=1, label="Target 1%")
    ax2.set_yticks(y, [labels[m] for m in methods])
    ax2.invert_yaxis()
    ax2.set_xlabel("99% VaR exceedance rate, %")
    ax2.set_title("Backtest of the option VaR methods")
    ax2.legend(loc="lower right")
    ax2.grid(axis="y", visible=False)

    fig.tight_layout()
    _save(fig, path)
    return fig
