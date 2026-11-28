"""Loading and saving of daily price data.

This module is the only place in the project that talks to a data source.
If the data source changes later (e.g. from Yahoo Finance to Sharadar),
only this file needs to be adapted.
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

# Project folder/data -> independent of where the script is being started
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _csv_path(ticker: str) -> Path:
    """Return the CSV path for a ticker, e.g. '^GSPC' -> data/GSPC.csv."""
    return DATA_DIR / f"{ticker.replace('^', '')}.csv"


def download_prices(ticker: str, start: str = "1998-01-01") -> pd.Series:
    """Download daily closing prices from Yahoo Finance and save them as CSV in data/.

    Parameters
    ----------
    ticker : Yahoo ticker symbol, e.g. "^GSPC" for the S&P 500 index.
    start  : first date to download, as "YYYY-MM-DD".

    Returns
    -------
    pd.Series of adjusted closing prices with the trading date as index.
    """
    # auto_adjust adjusts for dividends and stock splits. progress=False -> hides the download progress bar
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'.")

    # yfinance returns columns with two levels, so df["Close"] is a small DataFrame with one column
    # .squeeze turns the one-column DataFrame into a Series
    prices = df["Close"].squeeze("columns")

    # Give the Series a name and the index a clear label
    prices = prices.rename(ticker)
    prices.index.name = "Date"

    # Remove dates without a price
    prices = prices.dropna()

    # Create data/ if needed and save the prices as CSV
    DATA_DIR.mkdir(exist_ok=True)
    prices.to_csv(_csv_path(ticker))

    return prices


def load_prices(ticker: str) -> pd.Series:
    """Load previously downloaded prices for a ticker from data/.

    Raises FileNotFoundError with a hint if the prices have not been downloaded yet.
    """
    path = _csv_path(ticker)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run download_prices('{ticker}') first.")

    # Read the CSV file back in, with the dates as a real datetime index
    df = pd.read_csv(path, index_col=0, parse_dates=True)

    # The CSV has exactly one data column -> convert it to a Series
    prices = df.squeeze("columns")
    prices.name = ticker
    return prices
