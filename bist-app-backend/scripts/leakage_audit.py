"""Recheck frozen keys and outcomes, then run an isolated historical comparison."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from package.adversarial import screen, write_report
from package.intraday import DATA, N, REPORT
from package.v2 import COLUMNS
from .forward_data import CACHE, later_signals
from .forward_trees import folds
from .global_prices import BASE
from .v2_evaluate import metrics
from .v2_trees import splits, load

OUT = REPORT.parent / "leakage.json"


def check_panel(frame, x, seq, idx, symbols):
    """Reconstruct the target and same-time market mean from the complete grid."""
    if frame.duplicated(["symbol", "time"]).any() or not np.array_equal(frame.row, np.arange(len(x))):
        raise ValueError("Duplicate or permuted keys")
    if len(idx) != len(frame) or not ((idx % N >= 49) & (idx % N < N-1)).all():
        raise ValueError("Window crosses a session")
    if not np.array_equal(idx % N, (frame.time.dt.hour-10)*12+frame.time.dt.minute//5):
        raise ValueError("Timestamp mismatch")
    y = np.sign(seq[idx+1, 6] - seq[idx, 6]) + 1
    np.testing.assert_array_equal(y, frame.actual)
    np.testing.assert_allclose(x[:, 0], seq[idx, 0])
    returns = seq[:, 0].reshape(symbols, -1)
    visible = np.isfinite(returns).sum(axis=0)
    mean = np.nansum(returns, axis=0, dtype=float) / visible.clip(1)
    np.testing.assert_allclose(x[:, 36], mean[idx % len(mean)], atol=1e-7)


def summary(y, pred):
    m = metrics(y, pred)
    return {key: m[key] for key in ("rows", "correct", "accuracy", "macro_f1")}


def day_interval(date, values):
    """Resample entire sessions together, retaining the original row weighting."""
    groups = pd.DataFrame(dict(day=date, value=values)).groupby("day").value.agg(["sum", "size"])
    picks = np.random.default_rng(41).integers(0, len(groups), size=(3000, len(groups)))
    means = groups["sum"].to_numpy()[picks].sum(1) / groups["size"].to_numpy()[picks].sum(1)
    return np.quantile(means, [.025, .975]).tolist()


def walk(frame, x, names):
    dates = frame.time.to_numpy(dtype="datetime64[D]")
    y = frame.actual.to_numpy()
    blocks, results = [], []
    rng = np.random.default_rng(741)
    for tr, va in folds(dates):
        if dates[tr].max() >= dates[va].min():
            raise ValueError("Overlapping label horizon")
        print("Walk", dates[va].min(), len(tr), len(va), flush=True)
        weights, drift = screen(x, dates, names, train=tr)
        pred = dict(majority=np.full(len(va), np.bincount(y[tr]).argmax()),
                    reversal=1-np.sign(x[va, 0]).astype(int))
        for name, width in (("price", 36), ("market", 55), ("global", len(names)),
                            ("weighted", len(names)), ("permuted", 36)):
            if name == "weighted" and not drift["downweighted"]:
                pred[name] = pred["global"]
                continue
            model = lgb.LGBMClassifier(n_estimators=80, learning_rate=.065, num_leaves=15,
                                       min_child_samples=180, reg_lambda=12., random_state=741,
                                       n_jobs=4, force_col_wise=True, deterministic=True, verbosity=-1)
            target = rng.permutation(y[tr]) if name == "permuted" else y[tr]
            model.fit(x[tr, :width], target, sample_weight=weights if name == "weighted" else None)
            pred[name] = model.booster_.predict(x[va, :width], num_threads=4).argmax(1)
            print(name, float((y[va] == pred[name]).mean()), flush=True)
        results.append(dict(train=len(tr), start=str(dates[va].min()), end=str(dates[va].max()),
                            drift=drift, scores={k:summary(y[va], p) for k,p in pred.items()}))
        blocks.append(pd.DataFrame(dict(day=dates[va], y=y[va], **pred), index=va))
    data = pd.concat(blocks, verify_integrity=True)
    truth = data.y.to_numpy()
    aggregate = {}
    for name in pred:
        p = data[name].to_numpy()
        hit = (p == truth).astype(int)
        aggregate[name] = dict(**summary(truth, p), interval=day_interval(data.day, hit),
                               delta_vs_price_interval=day_interval(data.day, hit-(data.price == truth)))
    return dict(folds=results, sessions=data.day.nunique(), aggregate=aggregate)


def forward(part):
    frame = pd.read_csv(BASE/f"{part}_predictions.csv.gz", parse_dates=["time"])
    x = np.load(BASE/f"{part}_global.npy", mmap_mode="r")
    with np.load(BASE/f"{part}_sequence.npz") as src:
        seq, idx = src["seq"], src["idx"]
    count = len(seq) // (frame.time.dt.normalize().nunique()*N)
    check_panel(frame, x, seq, idx, count)
    groups = {"all": np.ones(len(frame), bool)}
    if part == "fresh":
        prior = pd.read_csv(CACHE/"partial.csv.gz", parse_dates=["time"])
        old = pd.MultiIndex.from_frame(prior[["symbol", "time"]])
        exact = pd.MultiIndex.from_frame(frame[["symbol", "time"]]).isin(old)
        np.testing.assert_array_equal(exact, frame.seen)
        groups["new_keys"] = ~exact
        groups["later_signals"] = later_signals(frame, prior)
    output = {}
    for key, mask in groups.items():
        g = frame.loc[mask]
        pred, truth = g.accuracy.to_numpy(), g.actual.to_numpy()
        body = np.sign(g.exit.round(4).to_numpy()-g.entry.round(4).to_numpy()).astype(int)+1
        output[key] = dict(first_signal=str(g.time.min()+pd.Timedelta(minutes=5)),
                           last_outcome=str(g.time.max()+pd.Timedelta(minutes=10)),
                           distinct_times=g.time.nunique(), symbols=g.symbol.nunique(),
                           model=metrics(truth,pred), reversal=summary(truth,1-np.sign(x[mask,0]).astype(int)),
                           label_changes=int((body!=truth).sum()), open_to_close=summary(body,pred),
                           class_counts=np.bincount(truth,minlength=3).tolist())
    return output


def daily():
    tr, va, te = splits()
    dates, end = load("date"), load("target_date")
    assert end[tr].max() < dates[va].min() and end[va].max() < dates[te].min()
    cal = pd.read_csv(DATA.parent/"v2/calendar.csv").date.to_numpy(dtype="datetime64[D]").astype(int)
    np.testing.assert_array_equal(cal[cal.searchsorted(dates)+5], end)
    _, drift = screen(load("x"), dates, COLUMNS, train=tr)
    return dict(train=len(tr), validation=len(va), test=len(te), purged=len(dates)-len(tr)-len(va)-len(te),
                drift=drift)


def main():
    matrix = DATA / "matrix"
    frame = pd.read_csv(BASE/"study.csv.gz", parse_dates=["time"])
    x = np.load(BASE/"study_global.npy", mmap_mode="r")
    names = json.loads((REPORT.parent/"global/columns.json").read_text())
    codes = json.loads((matrix/"codes.json").read_text())
    seq = np.load(matrix/"seq.npy", mmap_mode="r")
    idx = np.load(matrix/"minute_idx.npy")
    check_panel(frame, x, seq, idx, len(codes))
    np.testing.assert_array_equal(frame.symbol, np.array(codes)[idx // (len(seq)//len(codes))])
    np.testing.assert_array_equal(frame.time.to_numpy(dtype="datetime64[D]"),
                                  np.load(matrix/"minute_date.npy").astype("datetime64[D]"))
    np.testing.assert_array_equal(x[:, :36], np.load(matrix/"minute_x.npy", mmap_mode="r"))
    report = dict(study_rows=len(frame), daily=daily(), paired=forward("paired"), fresh=forward("fresh"),
                  walk=walk(frame, x, names))
    write_report(OUT, report)
    print(OUT)


if __name__ == "__main__":
    main()
