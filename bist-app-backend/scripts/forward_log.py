"""Append one pre-outcome prediction per symbol/day. No API credentials required."""
import argparse
import os
from datetime import datetime
import hashlib
import json

import pandas as pd

from package.features import DOWN, UP, HORIZON, LABELS
from package.v2 import DATA
from package.symbols import ISTANBUL

ROOT = DATA
LEDGER = ROOT.parent / "forecasts"


def record():
    from package.routers.signals import get_all_signals
    from package.services.analysis_service import MODEL_PATH
    if MODEL_PATH.parent.name != "live":
        raise ValueError("Set BIST_MODEL_VARIANT=v2")
    result = get_all_signals()
    today = datetime.now(ISTANBUL)
    if result["as_of"] != today.date().isoformat() or any(s["source"] != "yahoo" for s in result["signals"]):
        raise ValueError("Only record the completed live session on its own date")
    ledger = dict(recorded_at=today.isoformat(), version="v2", fusion=os.getenv("BIST_NEWS_FUSION")=="1",
                  config_sha256=hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(), **result)
    LEDGER.mkdir(parents=True, exist_ok=True)
    target = LEDGER / (result["as_of"] + ".json")
    with target.open("x", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(result["as_of"], result["count"], "with news", sum(r["news_count"] > 0 for r in result["signals"]),
          "unavailable", result["unavailable"])


def outcome(prices, sessions, day, row):
    if day not in sessions:
        return "missing"
    i = sessions.get_loc(day)
    window = sessions[i:i+HORIZON+1]
    if len(window) < HORIZON+1:
        return "pending"
    key = row["symbol"] + ".IS"
    if key not in prices or prices[key].reindex(window).isna().any():
        return "missing"
    close = prices[key]
    move = round(close.loc[window[-1]] / close.loc[day] - 1, 10)
    label = LABELS[0 if move <= DOWN else 2 if move >= UP else 1]
    return "correct" if label == row["recommendation"] else "wrong"


def score():
    data = pd.read_csv(ROOT / "prices.csv.gz", parse_dates=["date"])
    prices = {s: df.set_index("date").close for s, df in data.groupby("symbol")}
    sessions = pd.DatetimeIndex(pd.read_csv(ROOT / "calendar.csv", parse_dates=["date"]).date).sort_values()
    summary = dict(correct=0, wrong=0, pending=0, missing=0, unavailable=0)
    for path in sorted(LEDGER.glob("*.json")):
        report = json.loads(path.read_text(encoding="utf8"))
        if report.get("version") != "v2":
            continue
        summary["unavailable"] += len(report["unavailable"])
        for row in report["signals"]:
            summary[outcome(prices, sessions, pd.Timestamp(report["as_of"]), row)] += 1
    n = summary["correct"] + summary["wrong"]
    print(summary, "accuracy", summary["correct"] / n if n else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    if parser.parse_args().record:
        record()
    score()
