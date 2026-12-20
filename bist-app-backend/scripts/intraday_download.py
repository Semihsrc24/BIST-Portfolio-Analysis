"""Fetch rolling 5-minute windows. Retain dated snapshots for reproducible experiments."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import logging
from pathlib import Path
import time

import pandas as pd
import yfinance as yf

from package.symbols import ISTANBUL, active_codes
from package.routers.market import BIST30_SYMBOLS
from .v2_download import request_slot
from .download_checks import quotes

ROOT = Path("data/intraday")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)


def fetch(code, folder, now):
    path = folder / f"{code}.csv.gz"
    if path.is_file():
        return "ok"
    for attempt in range(2):
        request_slot()
        try:
            api = yf.Ticker(code+".IS")
            frame = api.history(interval="5m", period="60d", auto_adjust=False, actions=False,
                                raise_errors=True, timeout=25)
            if frame.empty:
                return "empty"
            meta = api.get_history_metadata()
            if any(meta.get(k)!=v for k,v in dict(exchangeName="IST",currency="TRY",
                                                   instrumentType="EQUITY",symbol=code+".IS").items()):
                return "identity_mismatch"
            if frame.index.tz is None:
                return "missing_timezone"
            frame.index = frame.index.tz_convert(ISTANBUL)
            frame = frame[frame.index + pd.Timedelta(minutes=5) <= now]
            if frame.empty:
                return "no_completed_bar"
            selected = frame[["Open","High","Low","Close","Volume"]].copy()
            selected.columns = selected.columns.str.lower()
            tmp = path.with_suffix(".part")
            selected.rename_axis("time").to_csv(tmp, compression={"method":"gzip","compresslevel":2})
            tmp.replace(path)
            return "ok"
        except Exception as exc:
            failure = type(exc).__name__
            if "RateLimit" in failure:
                request_slot(90)
            time.sleep(1+attempt)
    return failure


def download():
    now = datetime.now(ISTANBUL)
    if now.hour < 19:
        raise RuntimeError("Run after the local close, from 19:00 Istanbul time")
    folder = ROOT / "quotes" / now.date().isoformat()
    folder.mkdir(exist_ok=True,parents=True)
    universe = pd.read_csv("data/v2/coverage.csv")
    codes = active_codes([*BIST30_SYMBOLS, *universe.loc[~universe.retired,"symbol"]])
    report = dict(at=now.isoformat(), requested=len(codes), results={})
    print("Requested",len(codes),flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(fetch,c,folder,now): c for c in codes}
        for i, job in enumerate(as_completed(jobs),1):
            report["results"][jobs[job]]=job.result()
            if i%25==0 or i==len(codes):
                print(i,dict(Counter(report["results"].values())),flush=True)
                if i == len(codes):
                    quotes("minute_"+folder.name, folder, report["results"], now)
                tmp = folder/"manifest.tmp"
                tmp.write_text(json.dumps(report,indent=2,sort_keys=True))
                tmp.replace(folder/"manifest.json")


if __name__=="__main__":
    download()
