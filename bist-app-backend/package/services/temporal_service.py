"""Optional serving path. Keep the regular API free of PyTorch dependencies."""
from functools import lru_cache
import hashlib
import json
import numpy as np
from threading import Lock
import logging
import time

import pandas as pd
import yfinance as yf

from ..ensemble import serving_variant, serving_directory
from ..sequence_data import DATA, SERIES, STEPS, add_context, market_inputs, ROOT

logger = logging.getLogger(__name__)
_lock = Lock()


@lru_cache(maxsize=1)
def _load(variant):
    from ..temporal import Predictor
    from ..bert_news import BertNews, DIR

    if (DIR / "revision.txt").read_text().strip() != "b6e1de16c983e0f2c70664591ea3f22810072608":
        raise ValueError("Encoder mismatch")
    price = Predictor() if variant == "deep" else None
    if variant == "current":
        meta = json.loads((serving_directory() / "config.json").read_text())
    elif variant == "bert":
        meta = json.loads((ROOT / "saved_models/temporal/config.json").read_text())
    else:
        meta = price.meta
    for path, field in [(serving_directory() / "signals.zip", "technical_sha256"),
                        (DIR / "classifier.safetensors", "bert_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta[field]:
            raise ValueError("Incompatible model components")
    sentiment = BertNews()
    sentiment.weights = np.asarray(meta["tree_news_weights" if variant == "bert" else "news_weights"])
    if variant == "current":
        sentiment.multiplier = meta["multiplier"]
    return price, sentiment


def models():
    # Multiple watchlist workers can reach the cold-start path together.
    with _lock:
        return _load(serving_variant())


@lru_cache(maxsize=2)
def _market(source, bucket):
    if source == "archive":
        return {key: pd.read_csv(DATA / f"macro/{key}.csv", parse_dates=["date"],
                                 index_col="date").Close for key in SERIES}
    series = {}
    for key, ticker in SERIES.items():
        try:
            values = yf.Ticker(ticker).history(period="6mo", interval="1d", auto_adjust=False, timeout=8).Close
            values = values.dropna()
            values.index = pd.DatetimeIndex(values.index).tz_localize(None).normalize()
            series[key] = values[~values.index.duplicated(keep="last")].sort_index()
        except Exception:
            logger.warning("Could not get macro data for %s", key)
            series[key] = pd.Series(index=pd.DatetimeIndex([]), dtype=float)
    return series


def predict(frame, tree, source):
    net, _ = models()
    with _lock:
        quotes = _market(source, int(time.time() // 900))
    hist = frame.tail(STEPS)
    market = market_inputs(quotes, hist.date)
    missing = [key for key in SERIES if pd.isna(market[key + "_20"].iloc[-1])]
    return net.predict(add_context(hist, market), tree), missing
