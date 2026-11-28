"""Shared plot style and standard plots, so all figures in the project look alike."""

from pathlib import Path

import matplotlib.pyplot as plt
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
