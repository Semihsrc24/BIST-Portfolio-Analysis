"""Create independent 5-minute and matched five-session experiments."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json

import numpy as np
import pandas as pd

from package.intraday import DATA, REPORT, N, WINDOW, clean, timeline, features, five_minute_labels
from package.v2 import DATA as DAILY


def array_day(index):
    return index.values.astype("datetime64[D]").astype(np.int32)


def main(snapshot):
    folder = DATA / "quotes" / snapshot
    manifest = json.loads((folder/"manifest.json").read_text())
    if manifest["requested"] != len(manifest["results"]):
        raise RuntimeError("Snapshot incomplete")
    # V2 used a fixed 2025-26 holdout, never substitute the post-test live refit.
    frozen = DAILY / "predictions.csv.gz"
    days = pd.DatetimeIndex(pd.read_csv(DAILY/"calendar.csv",parse_dates=["date"]).date)
    if str(days[-1].date()) != snapshot:
        raise ValueError("Snapshot must match the V2 comparison calendar")
    days = days[-60:]
    stamps = timeline(days)
    predicted = pd.read_csv(frozen,parse_dates=["date"])
    predicted = predicted[predicted.date.isin(days)]
    if predicted.duplicated(["date","symbol"]).any():
        raise ValueError("Ambiguous V2 key")
    existing = {s:g.set_index("date") for s,g in predicted.groupby("symbol")}
    prices = pd.read_csv(DAILY/"prices.csv.gz",usecols=["symbol","date","close"],parse_dates=["date"])
    panel = prices[prices.date.isin(days)].pivot(index="date",columns="symbol",values="close").reindex(days)
    del prices
    counts = Counter()
    minutes,matched = defaultdict(list),defaultdict(list)
    sequence, codes, offset = [],[],0
    for code,state in sorted(manifest["results"].items()):
        if state!="ok":
            continue
        source = pd.read_csv(folder/(code+".csv.gz"))
        bars, stats = clean(source,code,days)
        counts.update(stats)
        aligned = bars.reindex(stamps)
        x,seq,ok = features(aligned)
        code_id = len(codes)
        codes.append(code+".IS")
        idx,y,r = five_minute_labels(aligned,ok)
        counts["no_next_bar"] += int((ok & (np.arange(len(ok))%N<N-1)).sum()-len(idx))
        counts["no_history"] += int((aligned.close.notna() & ~ok).sum())
        counts["valid_final_bar"] += int(ok[N-1::N].sum())
        minutes["x"].append(x.iloc[idx].to_numpy(np.float32))
        minutes["idx"].append((idx+offset).astype(np.int32))
        minutes["code"].append(np.full(len(idx),code_id,np.int16))
        minutes["date"].append(array_day(stamps[idx]))
        minutes["y"].append(y)
        minutes["change"].append(r.astype(np.float32))
        minutes["price"].append(aligned.close.to_numpy()[idx].astype(np.float32))
        minutes["slot"].append((idx%N).astype(np.int16))
        symbol = codes[-1]
        if symbol in existing:
            daily = existing[symbol].reindex(days)
            # Take the last regular-session candle for the same calendar date.
            # Label uses the official daily-close series, not the 17:55 candle.
            rows = np.flatnonzero(ok[N-1::N] & daily.actual.notna().to_numpy())
            chosen = rows*N+N-1
            if len(rows):
                path = panel[symbol].to_numpy()[rows[:,None]+np.arange(6)]
                if not np.isfinite(path).all():
                    raise ValueError("Invalid V2 target path")
                delta = np.round(path[:,-1]/path[:,0]-1,10)
                truth = np.select([delta<=-.03,delta>=.02],[0,2],default=1).astype(np.int8)
                if not np.array_equal(truth,daily.actual.to_numpy()[rows]):
                    raise ValueError("Daily target mismatch")
                matched["x"].append(x.iloc[chosen].to_numpy(np.float32))
                matched["idx"].append((chosen+offset).astype(np.int32))
                matched["code"].append(np.full(len(rows),code_id,np.int16))
                matched["date"].append(array_day(days[rows]))
                matched["end"].append(array_day(days[rows+5]))
                matched["y"].append(truth)
                matched["change"].append(delta.astype(np.float32))
                matched["prior"].append(daily[["sell","hold","buy"]].to_numpy()[rows].astype(np.float32))
                matched["baseline"].append(daily.predicted.to_numpy()[rows].astype(np.int8))
        offset += len(seq)
        sequence.append(seq)
        if len(codes)%100==0:
            print("Processed",len(codes),flush=True)
    out=DATA/"matrix"
    out.mkdir(exist_ok=True,parents=True)
    np.save(out/"seq.npy",np.concatenate(sequence),allow_pickle=False)
    counts["next_bar_targets"]=sum(map(len,minutes["y"]))
    counts["five_session_targets"]=sum(map(len,matched["y"]))
    if counts["usable"] != sum(counts[k] for k in ("no_history","no_next_bar","valid_final_bar","next_bar_targets")):
        raise ValueError("Unaccounted candles")
    for key,data in [("minute",minutes),("matched",matched)]:
        for field,values in data.items():
            np.save(out/f"{key}_{field}.npy",np.concatenate(values),allow_pickle=False)
    report = dict(snapshot=snapshot,source="Yahoo Finance via yfinance", window=WINDOW,counts=dict(counts),
                  symbols=len(codes), requested=manifest["requested"], sessions=len(days),
                  start=str(days.min().date()),last=str(days.max().date()),daily_eligible=len(predicted),
                  unavailable=[k for k,v in manifest["results"].items() if v!="ok"],
                  daily_hash=hashlib.sha256(frozen.read_bytes()).hexdigest(), columns=list(x.columns))
    REPORT.mkdir(exist_ok=True,parents=True)
    (REPORT/"audit.json").write_text(json.dumps(report,indent=2))
    (out/"codes.json").write_text(json.dumps(codes))
    print(report["symbols"],report["daily_eligible"],counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--snapshot",default="2026-12-15")
    main(parser.parse_args().snapshot)
