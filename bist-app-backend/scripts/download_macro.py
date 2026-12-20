"""Daily market context for sequence experiments. Never overwrite earlier snapshots."""
from pathlib import Path
import pandas as pd
import yfinance as yf

from package.sequence_data import SERIES
from .download_checks import market_series


def download():
    path = Path("data/processed/macro")
    path.mkdir(parents=True, exist_ok=True)
    for name, ticker in SERIES.items():
        data = yf.Ticker(ticker).history(start="2011-01-01", end="2026-12-12",
                                         interval="1d", auto_adjust=False, timeout=30)
        series = data.Close.dropna()
        series.index = pd.DatetimeIndex(series.index).tz_localize(None).normalize()
        if series.index.has_duplicates or series.empty or (series <= 0).any():
            raise ValueError(f"Bad input: {name}")
        market_series("macro_"+name, series)
        series.to_csv(path / (name + ".csv"), index_label="date")
        print(name, len(series), series.index.min(), series.index.max(), flush=True)


if __name__ == "__main__":
    download()
