"""Supplement old Turkish news with a bounded fresh RSS sample for the app universe."""
from concurrent.futures import ThreadPoolExecutor
import time
import json

import pandas as pd
import yfinance as yf
from package.headlines import ALIASES, rss, normalize
from package.symbols import ISTANBUL
from package.hybrid import NewsModel
from package.v2 import DATA, MODEL
from .download_checks import articles, market_series


def fetch(code):
    rows = []
    failed = 0
    ends = pd.date_range("2025-07-01", pd.Timestamp.now(tz=ISTANBUL).tz_localize(None), freq="2MS").to_list()
    ends.append(pd.Timestamp.now(tz=ISTANBUL).tz_localize(None).normalize()+pd.Timedelta(days=1))
    for start, end in zip(ends, ends[1:]):
        try:
            rows.extend(rss(code, f"after:{start.date()} before:{end.date()}"))
        except Exception as exc:
            failed += 1
            print(code,type(exc).__name__, flush=True)
            if getattr(getattr(exc,"response", None), "status_code", 0) == 429:
                break
        time.sleep(1.0)
    print(code,len(rows),failed,flush=True)
    return rows,failed


def main():
    for name, ticker in (("usd","USDTRY=X"),("gold","GC=F")):
        bars = yf.Ticker(ticker).history(start="2000-01-01",auto_adjust=False)
        if not bars.empty:
            bars.index=bars.index.tz_localize(None)
            market_series("v2_"+name, bars.Close)
            bars.Close.rename_axis("date").to_csv(DATA/(name+".csv"))
    with ThreadPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(fetch, ALIASES))
    raw = pd.DataFrame([r for rows, _ in result for r in rows])
    if raw.empty:
        raise ValueError("No RSS data")
    raw.published_at = pd.to_datetime(raw.published_at,utc=True,format="mixed")
    raw = raw[raw.published_at.dt.tz_convert(ISTANBUL).dt.date > pd.Timestamp("2025-07-01").date()].copy()
    raw["key"]=raw.title.map(normalize)
    raw.sort_values("published_at",inplace=True)
    raw.drop_duplicates(["symbol","published_at","key"],inplace=True)
    raw[["neg","neutral","pos"]] = NewsModel.load(MODEL/"news.json.gz").predict(raw.title)
    raw["key"] = pd.util.hash_pandas_object(raw.key,index=False).astype(str)
    articles("v2_rss", raw)
    raw[["symbol","published_at","key","neg","neutral","pos"]].to_csv(DATA/"rss.csv.gz",index=False)
    audit = dict(rows=len(raw),through=str(raw.published_at.max()),symbols=raw.symbol.nunique(),
                 failed_queries=sum(n for _,n in result))
    (DATA.parents[1]/"reports/v2_feed.json").write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__=="__main__":
    main()
