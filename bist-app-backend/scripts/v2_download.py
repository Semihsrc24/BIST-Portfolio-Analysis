"""Download a new daily panel. Treat failed, retired and suspended listings separately."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import json
import logging
import re
import time
from threading import Lock

import pandas as pd
import yfinance as yf

from package.symbols import ISTANBUL, CHANGES, DELISTED
from package.routers.market import BIST30_SYMBOLS
from .collect_kap import get, members
from .download_checks import quotes

DATA = Path("data/v2")
CACHE = DATA / "quotes"
GATE = Lock()
next_request = 0.0
logging.getLogger("yfinance").setLevel(logging.CRITICAL)


def request_slot(wait=0.):
    global next_request
    with GATE:
        if wait:
            next_request = max(next_request, time.monotonic() + wait)
            return
        time.sleep(max(0., next_request - time.monotonic()))
        next_request = time.monotonic() + .46


def collect(code, end):
    ticker = code + ".IS"
    path = CACHE / (code + ".csv.gz")
    status = CACHE / (code + ".json")
    if path.exists() and status.exists() and json.loads(status.read_text())["end"] == end:
        return "ok"
    for attempt in range(2):
        request_slot()
        try:
            api = yf.Ticker(ticker)
            frame = api.history(start="2000-01-01", end=end, interval="1d", auto_adjust=False,
                                actions=True, raise_errors=True, timeout=22)
            if frame.empty:
                return "empty"
            meta = api.get_history_metadata()
            if (meta.get("symbol") != ticker or meta.get("currency") != "TRY"
                    or meta.get("exchangeName") != "IST"
                    or meta.get("instrumentType") != ("INDEX" if code == "XU100" else "EQUITY")):
                return "identity_mismatch"
            frame = frame.rename_axis("date").reset_index()
            frame.columns = [key.lower().replace(" ", "_") for key in frame.columns]
            frame.date = frame.date.dt.tz_localize(None).dt.normalize()
            frame = frame[frame.date < end]
            if not len(frame):
                return "empty"
            frame["symbol"] = ticker
            tmp = path.with_suffix(".part")
            frame.to_csv(tmp, index=False, compression={"method": "gzip", "compresslevel": 2})
            tmp.replace(path)
            status.write_text(json.dumps(dict(symbol=ticker, end=end, rows=len(frame),
                                              first=str(frame.date.min().date()), last=str(frame.date.max().date()))))
            return "ok"
        except Exception as exc:
            error = type(exc).__name__
            if error in {"YFTzMissingError", "YFPricesMissingError", "YFInvalidPeriodError"}:
                return error
            if "RateLimit" in error:
                request_slot(75)
            time.sleep(2)
    return error


def main(refresh=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    now = datetime.now(ISTANBUL)
    end = (now.date() + timedelta(days=int(now.hour >= 19))).isoformat()
    listing = DATA / "candidates.txt"
    if refresh or not listing.exists():
        codes = sorted(members(get("bist-sirketler")))
        if len(codes) < 300:
            raise ValueError("KAP universe incomplete")
        listing.write_text("\n".join(codes), encoding="utf8")
    listed = set(listing.read_text(encoding="utf8").split())
    active = sorted(c for c in listed if re.fullmatch("[A-Z0-9]{4,5}", c) and c not in CHANGES and c not in DELISTED)
    retired = sorted(c for c, date in DELISTED.items() if date and date >= "2000-01-01"
                     and c not in listed and c not in CHANGES and re.fullmatch("[A-Z0-9]{4,5}", c))
    codes = list(dict.fromkeys(["XU100", *BIST30_SYMBOLS, *active, *retired]))
    print("exclusive end", end, "requested", len(codes), "retired", len(retired), flush=True)
    report = dict(end=end, start="2000-01-01", active=active, retired=retired, results={})
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(collect, c, end): c for c in codes}
        for i, f in enumerate(as_completed(futures), 1):
            result = f.result()
            report["results"][futures[f]] = result
            if i % 25 == 0 or i == len(codes):
                print(i, pd.Series(report["results"]).value_counts().to_dict(), flush=True)
                if i == len(codes):
                    quotes("daily", CACHE, report["results"], end, daily=True)
                dst = DATA / "download.json"
                dst.with_suffix(".tmp").write_text(json.dumps(report, indent=2, sort_keys=True))
                dst.with_suffix(".tmp").replace(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    main(parser.parse_args().refresh)
