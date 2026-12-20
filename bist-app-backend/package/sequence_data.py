"""Point-in-time context and trailing windows for daily multi-asset learners."""
from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURES, features
from .quality import clean_prices

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
SERIES = {"bist": "XU100.IS", "usd": "USDTRY=X", "gold": "GC=F", "brent": "BZ=F", "vix": "^VIX"}
RETURNS = (1, 5, 20)
CONTEXT = [f"{s}_{n}" for s in SERIES for n in (*RETURNS, "vol")] + [
    f"excess_{n}" for n in RETURNS]
PRICE = FEATURES + ["sell_share_60", "sell_share_180", "buy_share_60", "buy_share_180"]
COLUMNS = PRICE + CONTEXT
STEPS = 20


def market_inputs(quotes, dates):
    panel = pd.DataFrame({"date": pd.DatetimeIndex(dates).unique().sort_values()})
    for name in SERIES:
        close = quotes[name].sort_index()
        if close.index.has_duplicates or (close <= 0).any():
            raise ValueError(f"Bad series {name}")
        block = pd.DataFrame({f"{name}_{n}": close.pct_change(n, fill_method=None) for n in RETURNS})
        block[name + "_vol"] = block[name + "_1"].rolling(20).std()
        # Overseas and FX sessions can close later than the Istanbul exchange.
        panel = pd.merge_asof(panel, block.rename_axis("date").reset_index(), on="date",
                              direction="backward", allow_exact_matches=name == "bist",
                              tolerance=pd.Timedelta(days=7))
    return panel


def add_context(frame, inputs):
    frame = frame.merge(inputs, on="date", how="left", validate="many_to_one")
    for n in RETURNS:
        frame[f"excess_{n}"] = frame[f"return_{n}d"] - frame[f"bist_{n}"]
    return frame


def history_frame(raw):
    # Build the sequence from observed sessions only. Target availability, including
    # a later suspension, must never determine which observations are visible.
    clean, _ = clean_prices(raw)
    parts = []
    for symbol, group in clean.groupby("symbol"):
        part = features(group)
        parts.append(part.assign(symbol=symbol)[["symbol", "date", *PRICE]])
    return pd.concat(parts, ignore_index=True)


def observations(raw):
    history = history_frame(raw)
    series = {key: pd.read_csv(DATA / f"macro/{key}.csv", parse_dates=["date"],
                               index_col="date").Close for key in SERIES}
    return add_context(history, market_inputs(series, history.date))


def windows(history, targets):
    index = pd.MultiIndex.from_frame(history[["symbol", "date"]])
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("History must be ordered by symbol and date")
    ends = index.get_indexer(pd.MultiIndex.from_frame(targets[["symbol", "date"]]))
    symbols = history.symbol.to_numpy()
    if (ends < STEPS - 1).any() or (symbols[ends - STEPS + 1] != symbols[ends]).any():
        raise ValueError("Missing prior sessions")
    return ends[:, None] + np.arange(1 - STEPS, 1)


def standardize(x, mean, std):
    # Missing warmup and holidays map to the training mean.
    return np.nan_to_num((x - mean) / std, nan=0.).clip(-6, 6).astype(np.float32)
