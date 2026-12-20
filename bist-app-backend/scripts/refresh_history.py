"""Build a current archive separately from the immutable evaluation snapshots."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import pandas as pd
import yfinance as yf

from package.symbols import ISTANBUL, active_codes
from package.quality import clean_prices
from package.sequence_data import DATA, SERIES
from package.routers.market import BIST30_SYMBOLS
from .control_panel import CONTROL
from .download_checks import market_series, price_features, record


def retrieve(symbol, end):
    for attempt in range(3):
        try:
            frame = yf.Ticker(symbol).history(start="2011-01-01", end=end, interval="1d",
                                               auto_adjust=False, timeout=18)
            if not frame.empty:
                frame = frame.rename_axis("date").reset_index().rename(columns=str.lower)
                frame["date"] = frame.date.dt.tz_localize(None).dt.normalize()
                frame["symbol"] = symbol
                return frame[["symbol", "date", "open", "high", "low", "close", "volume"]]
        except Exception as exc:
            print(symbol, type(exc).__name__, flush=True)
        time.sleep(attempt + 1)
    return pd.DataFrame()


def refresh():
    now = pd.Timestamp.now(tz=ISTANBUL)
    end = (now + pd.Timedelta(days=int(now.hour >= 19))).date().isoformat()
    folder = DATA / "current"
    folder.mkdir(exist_ok=True, parents=True)
    report = json.loads(Path("reports/expanded.json").read_text())
    codes = active_codes([*BIST30_SYMBOLS, *report["added_symbols"], *CONTROL])
    tickers = [c + ".IS" for c in codes]
    print("Requested", len(tickers), "exclusive end", end, flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = list(pool.map(lambda s: retrieve(s, end), tickers))
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[raw.date < end]
    clean, audit = clean_prices(raw)
    record("current", price_features(clean.set_index("date")), audit)
    latest = clean.date.max()
    dates = clean.groupby("symbol").date.max()
    absent = sorted(set(tickers) - set(dates.index))
    stale = {k: str(v.date()) for k, v in dates.items() if v < latest}
    slices = clean.groupby("symbol").date.agg(["min", "max", "size"])
    if absent:
        print("no data", absent)
    if len(slices) < .95 * len(tickers):
        raise RuntimeError("Partial download. Current archive left unchanged.")
    path = folder / "prices.csv.gz"
    if path.exists():
        previous = pd.read_csv(path, usecols=["symbol","date"])
        if previous.date.max() > str(latest.date()) or set(previous.symbol) - set(dates.index):
            raise RuntimeError("Incomplete refresh. Current archive left unchanged.")
    macro = {}
    for key, ticker in SERIES.items():
        frame = retrieve(ticker, end)
        if frame.empty:
            raise RuntimeError(f"Missing {ticker}")
        frame = frame[frame.date < end]
        series = frame.set_index("date").close.dropna().sort_index()
        market_series("current_"+key, series)
        series.rename("Close").to_csv(folder / f"{key}.csv")
        macro[key] = str(series.index.max().date())
    clean.to_csv(folder / "pending.csv.gz", index=False)
    (folder / "pending.csv.gz").replace(path)
    slices.to_csv(folder / "symbols.csv")
    watch = clean[clean.symbol.isin([s+".IS" for s in BIST30_SYMBOLS])]
    original = pd.read_csv("data/raw/bist_ohlcv_10y.csv", usecols=["symbol","date"])
    new = clean[clean.symbol.isin(original.symbol) & (clean.date > original.date.max())]
    result = dict(requested=len(tickers), stocks=len(dates), first=str(clean.date.min().date()),
                  latest=str(latest.date()), on_latest=int((dates == latest).sum()), absent=absent,
                  stale=stale, original_end=original.date.max(), added_after_original=len(new),
                  watchlist_rows=len(watch), watchlist_on_latest=int((watch.date == latest).sum()),
                  audit=audit, macro=macro, fetched_at=now.isoformat())
    Path("reports/current.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    refresh()
