"""Audit daily OHLCV. A conflicting key is quarantined rather than guessed."""
import numpy as np
import pandas as pd

from .symbols import CHANGES, DELISTED

OHLCV = ["open", "high", "low", "close", "volume"]
KEY = ["symbol", "date"]


def clean_prices(raw):
    df = raw[KEY + OHLCV].copy().reset_index(drop=True)
    df["symbol"] = df.symbol.astype("string").str.strip().str.upper().str.removesuffix(".IS")
    df["date"] = pd.to_datetime(df.date, errors="coerce").dt.normalize()
    df[OHLCV] = df[OHLCV].apply(pd.to_numeric, errors="coerce")
    counts = {"input_rows": len(df)}

    def exclude(name, mask):
        nonlocal df
        counts[name] = int(mask.sum())
        df = df.loc[~mask].copy()

    exclude("invalid_key", df.date.isna() | ~df.symbol.str.fullmatch("[A-Z0-9]{2,10}", na=False))
    exclude("duplicates", df.duplicated())
    exclude("conflicting_rows", df.duplicated(KEY, keep=False))
    exclude("non_finite", ~np.isfinite(df[OHLCV]).all(axis=1))
    exclude("invalid_ohlcv", (df[OHLCV[:-1]] <= 0).any(axis=1) | (df.volume < 0)
            | (df.high < df[["open", "close", "low"]].max(axis=1))
            | (df.low > df[["open", "close"]].min(axis=1)))
    ends = {**DELISTED, **{k: v["date"] for k, v in CHANGES.items()}}
    cutoff = pd.to_datetime(df.symbol.map(ends))
    exclude("retired_code", cutoff.notna() & (df.date >= cutoff))
    counts["zero_volume_with_range"] = int(((df.volume == 0) & (df.high > df.low)).sum())
    exclude("zero_volume", df.volume == 0)
    df["symbol"] = df.symbol + ".IS"
    df = df.sort_values(KEY).reset_index(drop=True)
    counts["clean_rows"] = len(df)
    return df, counts
