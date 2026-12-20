"""Reproduce the archived demo without quote, RSS, or notification requests."""
from functools import lru_cache

import pandas as pd
from fastapi import HTTPException

from .fundamentals import assets
from .v2 import DATA
from .services.analysis_service import archive


def quote(symbol, name, period=None):
    history = archive().get(symbol + ".IS")
    if history is None or len(history) < 2:
        raise HTTPException(404, detail="Arşivde yeterli fiyat yok")
    prev, last = history.close.iloc[-2:]
    day = history.date.iloc[-1]
    row = dict(symbol=symbol, name=f"{name} · Arşiv {day.date()}", price=round(float(last), 4),
               source="archive", as_of=str(day.date()), logo_url="",
               change_percent=round(float(last / prev - 1) * 100, 4))
    if period:
        # The archive has daily bars. One-session change uses the two actual closes.
        if period == "1d":
            bars = history.tail(2)
        else:
            window = {"1w": pd.DateOffset(weeks=1), "1mo": pd.DateOffset(months=1),
                      "3mo": pd.DateOffset(months=3), "6mo": pd.DateOffset(months=6),
                      "1y": pd.DateOffset(years=1)}
            bars = history[history.date >= day - window.get(period, window["1mo"])]
        row["chart"] = [dict(date=str(r.date.date()), open=r.open, high=r.high, low=r.low, close=r.close)
                        for r in bars.itertuples()]
    return row


def watchlist(symbols, names):
    prices = archive()
    rows = [quote(code, names.get(code, code)) for code in symbols if code + ".IS" in prices]
    if not rows:
        raise HTTPException(404, detail="Arşivde fiyat yok")
    last = max(r["as_of"] for r in rows)
    return [r for r in rows if r["as_of"] == last]


@lru_cache(maxsize=1)
def indices():
    result = []
    for series, name in (("bist", "BIST 100"), ("usd", "USD/TRY"), ("gold", "Altın (ons)")):
        path = DATA / (series + ".csv")
        if not path.is_file():
            continue
        frame = pd.read_csv(path).dropna().sort_values("date")
        if len(frame) < 2:
            continue
        prev, last = frame.Close.iloc[-2:]
        result.append(dict(label=name + " · Arşiv", as_of=frame.date.iloc[-1], price=round(float(last), 4),
                           suffix={"usd": "₺", "gold": "$"}.get(series, ""),
                           change_percent=round(float(last / prev - 1) * 100, 4)))
    return result


def disclosures(symbols):
    data = assets()
    if not data:
        return []
    _, events, _ = data
    prices = archive()
    tickers = [code + ".IS" for code in symbols if code + ".IS" in prices]
    if not tickers:
        return []
    cutoff = max(prices[key].date.max() for key in tickers)
    rows = events[events.symbol.isin(tickers) & (events.published < cutoff)]
    items = rows.sort_values(["published", "id"], ascending=False).head(40)
    return [dict(title=f"{row.symbol.removesuffix('.IS')} · {row.title}", source="KAP · Arşiv",
                 published_at=row.published.isoformat(), url=f"https://www.kap.org.tr/tr/Bildirim/{row.id}",
                 sentiment=f"{row.tone:+.2f}", sentiment_score=row.tone, description="", image_url="")
            for row in items.itertuples()]
