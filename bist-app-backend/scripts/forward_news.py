"""Retrospective RSS supplement. Retain only dates, IDs and predictions."""
from concurrent.futures import ThreadPoolExecutor
import time
import pandas as pd
from package.headlines import rss, ALIASES, normalize
from package.hybrid import NewsModel
from package.v2 import MODEL, DATA
from .forward_data import CACHE
from .download_checks import articles


def get(code):
    time.sleep(.75)
    try:
        return rss(code,"after:2026-12-14 before:2026-12-18")
    except Exception as exc:
        print(code,type(exc).__name__, flush=True)
        return None


def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        batches = dict(zip(ALIASES,pool.map(get,ALIASES)))
    for code, batch in batches.items():
        if batch is None:
            time.sleep(2)
            batches[code] = get(code)
    rows = [item for batch in batches.values() if batch for item in batch]
    if not rows:
        raise ValueError("RSS not available")
    df = pd.DataFrame(rows)
    df["published_at"] = pd.to_datetime(df.published_at,utc=True)
    last = pd.to_datetime(pd.read_csv(DATA/"rss.csv.gz").published_at,utc=True).max()
    df = df[(df.published_at>last)&(df.published_at<pd.Timestamp("2026-12-18",tz="Europe/Istanbul"))].copy()
    df["key"] = pd.util.hash_pandas_object(df.title.map(normalize),index=False).astype(str)
    df = df.sort_values("published_at").drop_duplicates(["symbol","key"])
    df[["neg","neutral","pos"]] = NewsModel.load(MODEL/"news.json.gz").predict(df.title)
    if (CACHE/"fresh.csv.gz").exists():
        previous = pd.read_csv(CACHE/"fresh.csv.gz",dtype={"key":str})
        previous["published_at"] = pd.to_datetime(previous.published_at,utc=True)
        df = pd.concat([previous,df]).sort_values("published_at").drop_duplicates(["symbol","key"])
    articles("forward_rss", df)
    df[["symbol","published_at","key","neg","neutral","pos"]].to_csv(CACHE/"fresh.csv.gz",index=False)
    print("RSS",len(df),df.symbol.nunique(),df.published_at.min(),df.published_at.max())


if __name__=="__main__":
    main()
