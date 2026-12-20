"""Point-in-time market and disclosure features for a fixed forward study."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from package.intraday import DATA, MODEL, REPORT, N, clean, features, timeline, five_minute_labels
from package.v2 import DATA as DAILY
from package.adversarial import indexed_weights
from .forward_download import BASE, DATES

OUT = REPORT.parent / "forward"
WEIGHTS = MODEL.parent / "forward"
CACHE = DATA / "research"
RATIOS = ["equity_ratio", "current_ratio", "net_margin", "profit_assets", "sales_growth"]


def study_weights(d, train, name, key="x"):
    x = d[key]
    columns = [f"feature_{i}" for i in range(x.shape[1])]
    return indexed_weights(x, d["date"], columns, train, name)


def later_signals(bars, previous):
    """Previous times denote bar starts. Their labels mature ten minutes later."""
    if previous.empty or previous.time.isna().any():
        raise ValueError("Missing prior observation times")
    last_outcome = previous.time.max() + pd.Timedelta(minutes=10)
    return (bars.time + pd.Timedelta(minutes=5) >= last_outcome).to_numpy()


def history():
    root = DATA / "matrix"
    data = {k: np.load(root / f"minute_{k}.npy") for k in ("x", "idx", "date", "slot", "code", "y")}
    data["seq"] = np.load(root / "seq.npy")
    data["codes"] = json.loads((root / "codes.json").read_text())
    return data


def future(partial=False):
    days = pd.DatetimeIndex(["2026-12-18"] if partial else DATES)
    grid = timeline(days)
    folder = DATA/"partial" if partial else BASE
    manifest = json.loads((folder / "manifest.json").read_text())
    codes, blocks, seq, missing = [], [], [], []
    for code, status in sorted(manifest.items()):
        if status != "ok":
            missing.append(code)
            continue
        bars, _ = clean(pd.read_csv(folder / (code + ".csv.gz")), code, days)
        if partial:
            bars = bars[bars.index < pd.Timestamp("2026-12-18 15:00")]
        aligned = bars.reindex(grid)
        x, sequence, ok = features(aligned)
        idx, y, _ = five_minute_labels(aligned, ok)
        # Even a symbol with no eventual target contributes its observed returns.
        # Dropping it here selects today's market basket using future trades.
        blocks.append(dict(x=x.iloc[idx].to_numpy(np.float32), code=np.full(len(idx), len(codes)),
                           date=grid[idx].values.astype("datetime64[D]").astype(int),
                           slot=idx % N, idx=idx + len(codes)*len(grid), y=y,
                           entry=aligned.open.to_numpy()[idx+1], exit=aligned.close.to_numpy()[idx+1]))
        seq.append(sequence)
        codes.append(code + ".IS")
    if not any(len(b["idx"]) for b in blocks) or len(manifest) != (30 if partial else 631):
        raise ValueError("Incomplete forward download")
    return dict(codes=codes, seq=np.concatenate(seq), unavailable=missing,
                **{k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]})


def asof(frame, events, fields, limit):
    # Both timestamps use local naive Istanbul time. Exclude simultaneous publications.
    return pd.merge_asof(frame.sort_values("time"), events[["symbol", "time", *fields]].sort_values("time"),
                         by="symbol", on="time", direction="backward", allow_exact_matches=False,
                         tolerance=pd.Timedelta(days=limit)).sort_values("row")[fields].reset_index(drop=True)


def contexts(frame, supplement=False):
    news = pd.concat([pd.read_csv(DAILY / name) for name in ("tone.csv.gz", "rss.csv.gz")])
    if supplement:
        news = pd.concat([news, pd.read_csv(CACHE/"fresh.csv.gz")])
    news = news.drop_duplicates(["symbol", "published_at", "key"])
    news["symbol"] = news.symbol.str.removesuffix(".IS") + ".IS"
    news["time"] = pd.to_datetime(news.published_at, utc=True).dt.tz_convert("Europe/Istanbul").dt.tz_localize(None)
    news["sentiment"] = news.pos - news.neg
    events = pd.read_csv(DAILY / "kap/events.csv.gz")
    statements = pd.read_csv(DAILY / "kap/statements.csv")
    for df in (events, statements):
        df["time"] = pd.to_datetime(df.published, format="mixed")
    news = news.groupby(["symbol", "time"], as_index=False).sentiment.mean()
    events = events.groupby(["symbol", "time"], as_index=False).tone.mean()
    return pd.concat([asof(frame, news, ["sentiment"], 3), asof(frame, events, ["tone"], 7),
                      asof(frame, statements, RATIOS, 180)], axis=1).replace([np.inf, -np.inf], np.nan)


def enrich(d, supplement=False):
    stamp = d["date"].astype("datetime64[D]") + (600 + 5*d["slot"].astype(int)).astype("timedelta64[m]")
    sym = np.array(d["codes"])[d["code"]]
    frame = pd.DataFrame(dict(time=stamp.astype("datetime64[ns]"), symbol=sym, row=np.arange(len(sym))))
    if frame.duplicated(["symbol", "time"]).any():
        raise ValueError("Duplicate observations")
    ctx = contexts(frame, supplement)
    d["coverage"] = {k:int(ctx[k].notna().sum()) for k in ctx}
    # Aggregate all observable returns before checking whether the next bar traded.
    seq, idx = d["seq"], d["idx"]
    width = len(seq) // len(d["codes"])
    daily = seq[:, 0].reshape(len(d["codes"]), width)
    market = pd.DataFrame(daily).agg(["mean", "std"]).to_numpy().T[idx % width]
    close = seq[:, 6]
    diffs = np.stack([np.round(close[idx-i] - close[idx-i-1], 4) for i in range(10)], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tick = np.where(diffs != 0, np.abs(diffs), np.inf).min(1)
        tick[~np.isfinite(tick)] = 0
    extra = np.column_stack([market, seq[idx, 0]-market[:, 0], np.log(close[idx]),
                             tick/close[idx], np.sign(diffs), seq[idx, 5],
                             seq[idx-1, 4], seq[idx-2, 4], seq[idx-1, 2]])
    d["tech"] = np.column_stack([d["x"], extra]).astype(np.float32)
    if not np.isfinite(d["tech"]).all():
        raise ValueError("Invalid market context")
    d["full"] = np.column_stack([d["tech"], ctx.to_numpy()]).astype(np.float32)
    d["frame"] = frame
    return d
