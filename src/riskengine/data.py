"Loading and saving of stock prices"

from pathlib import Path

import pandas as pd
import yfinance as yf

# Projectfolder/data -> independent of where the script is beeing started

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _csv_path(ticker: str) -> Path:
    return DATA_DIR / f"{ticker.replace('^', '')}.csv"


def download_prices(ticker: str, start: str = "1998-01-01") -> pd.Series:
    # auto_adjust adjusts for dividens and stock splits. progress = False -> hides the download progress bar
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'.")

    # yfinance versions return columns with two levels, df["Close"], is a small Data frame with one column
    # .squeeze turns the DataFrame into a Series
    prices = df["Close"].squeeze("columns")

    # giving the Series a name and the index for a clear label
    prices = prices.rename(ticker)
    prices.index.name = "Date"

    # Remove date without a price
    prices = prices.dropna()

    # create data and save it in csv
    DATA_DIR.mkdir(exist_ok=True)
    prices.to_csv(_csv_path(ticker))

    return prices


def load_prices(ticker: str) -> pd.Series:
    path = _csv_path(ticker)
    if not path.exists():
        raise FileNotFoundError(f"File not found for ticker ()'{ticker}').")

    # Read csv file back in
    df = pd.read_csv(path, index_col=0, parse_dates=True)

    # The csv has exactly one data column -> convert it to series
    prices = df.squeeze("columns")
    prices.name = ticker
    return prices
