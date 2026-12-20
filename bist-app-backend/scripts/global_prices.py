"""Freeze a new partial day, two years of hourly context, and daily global markets."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from datetime import datetime
import json
import pandas as pd
import yfinance as yf

from package.intraday import DATA
from package.symbols import ISTANBUL, active_codes
from package.routers.market import BIST30_SYMBOLS
from .intraday_download import fetch
from .v2_download import request_slot
from .download_checks import quotes, global_markets

BASE = DATA / "global"
RUN = DATA / "turkey"
END = datetime(2026,12,18,15,15,tzinfo=ISTANBUL)
SERIES = {"brent":"BZ=F", "usd":"USDTRY=X", "market":"XU100.IS"}


def history(name, ticker, daily=False):
    path = BASE / ("daily" if daily else "hour") / (name+".csv.gz")
    if path.exists():
        return "ok"
    path.parent.mkdir(exist_ok=True,parents=True)
    for _ in range(2):
        request_slot()
        try:
            api = yf.Ticker(ticker)
            since = "2000-01-01" if daily else "2024-12-22"
            data = api.history(start=since, interval="1d" if daily else "1h",
                               auto_adjust=False, actions=False, raise_errors=True,timeout=22)
            if api.get_history_metadata().get("symbol")!=ticker:
                return "identity_mismatch"
            if daily:
                data.index=data.index.tz_localize(None)
                data=data[data.index<pd.Timestamp("2026-12-18")]
            else:
                data.index=data.index.tz_convert(ISTANBUL)
                data=data[data.index+pd.Timedelta(hours=1)<=END]
            if data.empty or not data.index.is_unique:
                return "invalid"
            data[["Close","Volume"]].rename_axis("time").to_csv(path)
            return "ok"
        except Exception as exc:
            error = type(exc).__name__
            if "RateLimit" in error:
                request_slot(90)
    return error


def main():
    if datetime.now(ISTANBUL)<END:
        raise ValueError("Partial snapshot still open")
    folder=BASE/"quotes"
    folder.mkdir(parents=True,exist_ok=True)
    records=json.loads((DATA/"quotes/2026-12-15/manifest.json").read_text())["results"]
    codes=active_codes(list(records))
    results={}
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs={pool.submit(history,name,ticker,daily):("daily_" if daily else "hour_")+name
              for name,ticker in SERIES.items() for daily in (False,True)}
        jobs.update({pool.submit(history,c,c+".IS"):"stock_"+c for c in active_codes(BIST30_SYMBOLS)})
        jobs.update({pool.submit(fetch,c,folder,END):c for c in codes})
        for j in as_completed(jobs):
            results[jobs[j]]=j.result()
            if len(results)%50==0 or len(results)==len(jobs):
                print(len(results),Counter(results.values()),flush=True)
                if len(results) == len(jobs):
                    quotes("global", folder, results, END)
                    global_markets(BASE, results)
                (BASE/"manifest.json").write_text(json.dumps(results,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
