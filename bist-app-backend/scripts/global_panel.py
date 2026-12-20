"""Prepare uniformly aligned bars from historical and forward snapshots."""
import argparse
import json
import numpy as np
import pandas as pd
from package.intraday import DATA, clean, features, timeline, five_minute_labels, N
from .forward_data import history, enrich
from .global_prices import BASE, RUN


def prepare(dates, folder, manifest):
    days = pd.DatetimeIndex(dates)
    grid = timeline(days)
    blocks, sequences, codes = [], [], []
    for code, status in sorted(manifest.items()):
        if status != "ok" or "_" in code:
            continue
        frame, _ = clean(pd.read_csv(folder/(code+".csv.gz")),code,days)
        bars = frame.reindex(grid)
        x, seq, ok = features(bars)
        idx, y, _ = five_minute_labels(bars,ok)
        # Compute the contemporaneous market mean across all observable stocks,
        # including symbols for which the following bar is never observed.
        blocks.append(dict(x=x.iloc[idx].to_numpy(np.float32), code=np.full(len(idx),len(codes)),
                           date=grid[idx].values.astype("datetime64[D]").astype(int), slot=idx%N,
                           idx=idx+len(codes)*len(grid), y=y, entry=bars.open.to_numpy()[idx+1],
                           exit=bars.close.to_numpy()[idx+1]))
        sequences.append(seq)
        codes.append(code+".IS")
    if len(codes)<600:
        raise ValueError("Download incomplete")
    return dict(seq=np.concatenate(sequences), codes=codes,
                **{key:np.concatenate([b[key] for b in blocks]) for key in blocks[0]})


def save(which):
    RUN.mkdir(parents=True,exist_ok=True)
    if which=="study":
        d=history()
    else:
        folder=DATA/"forward" if which=="paired" else BASE
        manifest=json.loads((folder/"manifest.json").read_text())
        if which=="paired":
            d=prepare(["2026-12-16","2026-12-17"],folder,manifest)
        else:
            if len([k for k in manifest if "_" not in k])!=631:
                raise ValueError("Missing quotes")
            d=prepare(["2026-12-18"],folder/"quotes",manifest)
    d=enrich(d,supplement=which!="study")
    frame=d["frame"]
    frame["actual"]=d["y"]
    if which!="study":
        frame["entry"],frame["exit"]=d["entry"],d["exit"]
    if which=="paired":
        previous=pd.read_csv(DATA/"research/forward_rss.csv.gz",parse_dates=["time"])
        keys=["time","symbol","actual"]
        pd.testing.assert_frame_equal(frame[keys],previous[keys],check_dtype=False)
    frame.to_csv(RUN/(which+".csv.gz"),index=False)
    np.save(RUN/(which+".npy"),d["full"])
    if which!="study":
        np.savez(RUN/(which+"_sequence.npz"),idx=d["idx"],seq=d["seq"])
    print(which,len(frame),frame.symbol.nunique(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("parts",nargs="+",choices=["study","paired","fresh"])
    for part in parser.parse_args().parts:
        save(part)
