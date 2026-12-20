"""Aggregate original one-minute observations without using supplied return labels."""
import json
import numpy as np
import pandas as pd
from package.intraday import clean, features, timeline, five_minute_labels
from .forward_data import CACHE, DAILY, OUT, enrich, study_weights
from .download_checks import price_features, record

URL = ("https://huggingface.co/datasets/umarigan/stock_intraday_data/resolve/main/"
       "bq-results-20230525-073506-1685000159709.csv")


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "legacy.csv"
    if not path.exists():
        import requests
        with requests.get(URL, stream=True, timeout=90) as response:
            response.raise_for_status()
            with path.with_suffix(".part").open("wb") as f:
                for chunk in response.iter_content(1048576):
                    f.write(chunk)
        if path.with_suffix(".part").stat().st_size != 453669938:
            raise ValueError("Unexpected dataset size")
        path.with_suffix(".part").replace(path)
    cols = ["datetime", "symbol", "open", "high", "low", "close", "volume"]
    df = pd.read_csv(path, usecols=cols)
    audit = dict(raw=len(df))
    df["dt"] = pd.to_datetime(df.pop("datetime"), utc=True).dt.tz_convert("Europe/Istanbul")
    audit["first"] = str(df.dt.min())
    audit["last"] = str(df.dt.max())
    df = df.drop_duplicates()
    audit["duplicates"] = audit["raw"] - len(df)
    conflict = df.duplicated(["symbol", "dt"], keep=False)
    audit["conflicts"] = int(conflict.sum())
    valid = (~conflict & df.dt.eq(df.dt.dt.floor("min")) & df.dt.dt.hour.between(10,17)
             & np.isfinite(df[cols[2:]]).all(axis=1) & (df.low>0) & (df.volume>=0)
             & (df.high>=df[["open","close"]].max(axis=1)) & (df.low<=df[["open","close"]].min(axis=1)))
    df = df[valid].sort_values("dt")
    df["time"] = df.dt.dt.floor("5min")
    bars = df.groupby(["symbol","time"]).agg(open=("open","first"), high=("high","max"),
        low=("low","min"),close=("close","last"), volume=("volume","sum"), count=("dt","size")).reset_index()
    del df
    audit["incomplete"] = int((bars["count"]!=5).sum())
    bars = bars[bars["count"]==5].copy()
    record("legacy", price_features(bars.set_index("time")), audit)
    bars["date"] = bars.time.dt.tz_localize(None).dt.normalize()
    print(audit, len(bars),flush=True)
    prices = pd.read_csv(DAILY/"prices.csv.gz", usecols=["symbol","date","close"], parse_dates=["date"])
    days = pd.DatetimeIndex(sorted(set(bars.date).intersection(prices.date)))
    # Check daily relative moves to avoid confusing split-adjusted price scales.
    last = bars.groupby(["symbol","date"]).tail(1).merge(prices,on=["symbol","date"],suffixes=("","_v2"))
    ratio = last.close / last.close_v2
    stable = ratio.groupby(last.symbol).agg(["min","max","size"])
    accepted = stable[(stable["size"]>=5)&(stable["max"]/stable["min"]<=1.10)].index
    audit.update(days=len(days), accepted=len(accepted), symbols=bars.symbol.nunique())
    grid = timeline(days)
    blocks, codes, sequences = [], [], []
    for code, frame in bars[bars.symbol.isin(accepted)].groupby("symbol"):
        data, _ = clean(frame,code.removesuffix(".IS"),days)
        aligned = data.reindex(grid)
        x, seq, ok = features(aligned)
        idx, y, _ = five_minute_labels(aligned,ok)
        blocks.append(dict(x=x.iloc[idx].to_numpy(np.float32), code=np.full(len(idx),len(codes)),
                           date=grid[idx].values.astype("datetime64[D]").astype(int),
                           slot=idx%96, idx=idx+len(codes)*len(grid),y=y))
        sequences.append(seq)
        codes.append(code)
    audit.update(used=len(codes), labelled_symbols=sum(bool(len(b["y"])) for b in blocks),
                 labels=sum(len(b["y"]) for b in blocks))
    OUT.mkdir(parents=True,exist_ok=True)
    if blocks:
        d = enrich(dict(seq=np.concatenate(sequences), codes=codes,
                        **{k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}))
        weights = study_weights(d, np.arange(len(d["y"])), "legacy", "full")
        np.savez(CACHE/"legacy.npz", full=d["full"], y=d["y"], weights=weights)
    (OUT/"legacy.json").write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__=="__main__":
    main()
