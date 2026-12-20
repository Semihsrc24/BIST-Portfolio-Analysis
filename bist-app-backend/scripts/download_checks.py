"""Screen each completed ML download, including cache hits, before publishing it."""
from collections import Counter
import json
import re

import numpy as np
import pandas as pd

from package.adversarial import REPORTS, screen, write_report
from package.intraday import DATA, clean
from package.symbols import ISTANBUL
from package.v2 import DATA as DAILY
from .v2_prepare import cleaned


def record(name, features, counts):
    if features.empty:
        raise ValueError(f"{name}: no usable data")
    dates = features.index.normalize().tz_localize(None)
    values = features.to_numpy(dtype=np.float32)
    if np.isinf(values).any():
        raise ValueError(f"{name}: infinite values")
    _, report = screen(values, dates, list(features.columns))
    report["quality"] = dict(counts)
    write_report(REPORTS/"downloads"/f"{name}.json", report)
    print("Adversarial", name, report["status"], report["auc"], flush=True)
    return report


def price_features(bars):
    """Use scale-free candle features. No price targets, time or symbol IDs."""
    return pd.DataFrame(dict(body=bars.close / bars.open - 1,
                             span=(bars.high - bars.low) / bars.close,
                             position=((bars.close-bars.low)/(bars.high-bars.low)).where(bars.high>bars.low, .5),
                             log_volume=np.log1p(bars.volume)), index=bars.index)


def quotes(name, folder, results, cutoff, *, daily=False):
    """Raw snapshots remain intact. Use the same quality filters as preparation."""
    stats, blocks = Counter(), []
    cutoff = pd.Timestamp(cutoff)
    for code, state in sorted(results.items()):
        if state != "ok" or "_" in code:
            continue
        if not re.fullmatch("[A-Z0-9]{2,10}", code):
            raise ValueError("Unexpected quote key")
        raw = pd.read_csv(folder / f"{code}.csv.gz")
        if daily:
            if set(raw.symbol) != {code+".IS"} or (pd.to_datetime(raw.date) >= cutoff).any():
                raise ValueError(f"Unexpected symbol or date in {code}")
            if code == "XU100":
                market_series(name+"_index", raw.set_index("date").close)
                continue
            bars, counts = cleaned(raw)
            bars = bars.set_index("date")
        else:
            t = pd.to_datetime(raw.time, utc=True, errors="coerce", format="mixed").dt.tz_convert(ISTANBUL)
            if (t + pd.Timedelta(minutes=5) > cutoff).any():
                raise ValueError(f"Incomplete bar in {code}")
            days = t.dt.tz_localize(None).dt.normalize().dropna().unique()
            bars, counts = clean(raw, code, days)
        stats.update(counts)
        if len(bars):
            blocks.append(price_features(bars).astype("float32"))
    if not blocks:
        raise ValueError("No usable quote files")
    return record(name, pd.concat(blocks), stats)


def market_series(name, series):
    """Detect invalid closes and time conflicts before a market series is consumed."""
    t = pd.DatetimeIndex(pd.to_datetime(series.index))
    if t.hasnans or t.has_duplicates or not t.is_monotonic_increasing:
        raise ValueError(f"{name}: invalid market timestamps")
    s = pd.Series(series.to_numpy(dtype=float), index=t)
    # Negative futures settlements are possible. Keep the original observation
    # in the snapshot but do not use it in positive-price relative changes.
    excluded = int((s <= 0).sum())
    if not np.isfinite(s).all() or (excluded and name != "global_daily_wti"):
        raise ValueError(f"{name}: invalid market price")
    r = s.where(s>0).pct_change(fill_method=None)
    return record(name, pd.DataFrame(dict(change=r, magnitude=r.abs(), risk=r.rolling(10).std())),
                  dict(rows=len(s), nonpositive=excluded))


def events(name, frame, stamps, *, text=None, numeric=(), keys=()):
    """Check publication times and input features only. Never read sentiment labels."""
    t = pd.DatetimeIndex(pd.to_datetime(stamps, errors="coerce", utc=True, format="mixed"))
    if t.hasnans or (keys and frame.duplicated(list(keys)).any()):
        raise ValueError(f"{name}: invalid publication time or duplicate key")
    values = frame.loc[:, list(numeric)].astype(float).copy()
    if text:
        title = frame[text].fillna("").astype(str)
        values["length"] = title.str.len()
        values["digits"] = title.str.count(r"\d") / values.length.clip(lower=1)
        values["words"] = title.str.split().str.len()
    if not len(values.columns):
        raise ValueError("No features to check")
    values.index = t.tz_convert(ISTANBUL)
    return record(name, values, dict(rows=len(frame)))


def articles(name, frame):
    scores = ["neg", "neutral", "pos"]
    p = frame[scores].to_numpy(float)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid sentiment scores")
    return events(name, frame, frame.published_at, numeric=scores, keys=["symbol","published_at","key"])


def archive(name, frame):
    t = pd.to_datetime(frame.tarih+" "+frame.saat, errors="coerce").dt.tz_localize(ISTANBUL)
    valid = t.notna() & frame.konu.fillna("").str.strip().ne("")
    return events(name, frame.loc[valid], t[valid], text="konu")


def disclosures(statements, events_frame):
    for name, frame, cols in (("statements", statements, ["equity_ratio","current_ratio","net_margin",
                                                          "profit_assets","sales_growth"]),
                              ("events", events_frame, ["tone"])):
        t = pd.to_datetime(frame.published, format="mixed").dt.tz_localize(ISTANBUL)
        events("kap_"+name, frame, t, numeric=cols, keys=["symbol","id"])


def global_markets(folder, results):
    for kind in ("daily","hour"):
        for path in sorted((folder/kind).glob("*.csv.gz")):
            key = path.name.split('.')[0]
            if results.get(("stock_" if key.isupper() else kind+"_")+key) == "ok":
                market_series(f"global_{kind}_{key}", pd.read_csv(path,index_col="time").Close)


def cached_context():
    global_markets(DATA/"global", json.loads((DATA/"global/manifest.json").read_text()))
    for name in ("usd", "gold"):
        market_series("v2_"+name, pd.read_csv(DAILY/f"{name}.csv",index_col="date").Close)
    archive("headlines", pd.read_csv(DAILY/"headlines.csv.gz"))
    for name, path in (("v2_rss", DAILY/"rss.csv.gz"), ("tone", DAILY/"tone.csv.gz"),
                       ("forward_rss", DATA/"research/fresh.csv.gz")):
        articles(name, pd.read_csv(path, dtype={"key": str}))
    news = pd.read_csv(DATA/"global/news.csv.gz")
    events("global_news", news, pd.to_datetime(news.time).dt.tz_localize(ISTANBUL),
           numeric=["score"], keys=["mode","key","hash"])
    disclosures(pd.read_csv(DAILY/"kap/statements.csv"), pd.read_csv(DAILY/"kap/events.csv.gz"))


def cached():
    """Offline replay for the archived experiment. Does not rewrite data or models."""
    daily = json.loads((DAILY/"download.json").read_text())
    quotes("daily", DAILY/"quotes", daily["results"], daily["end"], daily=True)
    for path in sorted((DATA/"quotes").glob("*/manifest.json")):
        meta = json.loads(path.read_text())
        quotes("minute_"+path.parent.name, path.parent, meta["results"], meta["at"])
    for name, end in (("forward","2026-12-18"), ("partial","2026-12-18 15:00"),
                      ("global","2026-12-18 15:15")):
        folder = DATA/name
        results = json.loads((folder/"manifest.json").read_text())
        quotes(name, folder/"quotes" if name=="global" else folder, results, pd.Timestamp(end,tz=ISTANBUL))
    cached_context()


if __name__ == "__main__":
    cached()
