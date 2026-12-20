"""The same backward-only inputs are used for training and FastAPI serving."""
from pathlib import Path
import numpy as np
import pandas as pd

from .hybrid import news_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/v2"
MODEL = ROOT / "saved_models/v2"
LENGTH, HORIZON = 50, 5
LABELS = ["SAT", "TUT", "AL"]
NEWS = ["tone", "neutral", "frequency"]
SEQ = ["return1", "gap", "body", "span", "location", "volume_z", "wma", "return5"]
COLUMNS = SEQ + ["return3", "return10", "return20", "return50", "risk5", "risk20", "risk50",
                 "risk100", "risk_ratio", "rsi", "range_mean", "gap_mean", "down", "sma", "drawdown",
                 "quiet20", "quiet50", "quiet100", "up50", "down50", "downside", "momentum",
                 "trend", "impact", "liquidity", "gap_risk", *NEWS]


def signals(bars, articles=None):
    close = bars.close
    r = close.pct_change(fill_method=None)
    gap = bars.open / close.shift() - 1
    width = (bars.high - bars.low) / close
    position = ((close - bars.low) / (bars.high - bars.low)).mask(bars.high == bars.low, .5)
    v = np.log1p(bars.volume)
    # Weighted moving average of the last ten closes, including the observed close.
    wma = sum((10 - i) * close.shift(i) for i in range(10)) / 55
    gain = r.clip(lower=0).rolling(14).sum()
    moves = r.abs().rolling(14).sum()
    d = dict(return1=r, gap=gap, body=close / bars.open - 1, span=width,
             location=position, volume_z=v - v.rolling(20).mean(), wma=close / wma - 1,
             rsi=(gain / moves).mask(moves == 0, .5), range_mean=width.rolling(50).mean(),
             gap_mean=gap.abs().rolling(20).mean(), down=(r < 0).astype(float).where(r.notna()).rolling(20).mean(),
             sma=close / close.rolling(50).mean() - 1, drawdown=close / close.rolling(50).max() - 1,
             downside=r.clip(upper=0).pow(2).rolling(20).mean().pow(.5),
             impact=(r.abs() / width.clip(lower=.001)).rolling(20).mean(),
             liquidity=v.rolling(5).mean() - v.rolling(50).mean(), gap_risk=gap.rolling(20).std())
    for n in [3, 5, 10, 20, 50]:
        d[f"return{n}"] = close.pct_change(n, fill_method=None)
    for n in [5, 20, 50, 100]:
        d[f"risk{n}"] = r.rolling(n, min_periods=min(n, 80)).std()
    d["risk_ratio"] = d["risk5"] / d["risk50"].clip(lower=.001)
    past = d["return5"].round(10)
    quiet = past.between(-.03, .02, inclusive="neither").astype(float).where(past.notna())
    for n in [20, 50, 100]:
        d[f"quiet{n}"] = quiet.rolling(n, min_periods=min(n, 80)).mean()
    d["up50"] = (past >= .02).astype(float).where(past.notna()).rolling(50).mean()
    d["down50"] = (past <= -.03).astype(float).where(past.notna()).rolling(50).mean()
    d["trend"] = d["return20"] / d["risk50"].clip(lower=.001)
    d["momentum"] = d["return5"] / d["risk20"].clip(lower=.001)
    out = pd.DataFrame(d, index=bars.index)
    news = news_features(bars.index, articles) if articles is not None else np.zeros((len(out), 4))
    out[NEWS] = news[:, :3]
    out["count"] = news[:, 3]
    return out.replace([np.inf,-np.inf], np.nan)


def outcomes(close):
    # Index must be the exchange grid, including gaps in the symbol's own history.
    future = (close.shift(-HORIZON) / close - 1).round(10)
    observed = close.notna().rolling(HORIZON + 1).sum().shift(-HORIZON) == HORIZON + 1
    y = pd.Series(np.select([future <= -.03, future >= .02], [0, 2], default=1), index=close.index)
    return y.where(observed), future.where(observed)


def check_labels(close, positions, labels):
    values = close.to_numpy()
    if len(positions) == 0:
        return
    paths = values[positions[:, None] + np.arange(6)]
    if not np.isfinite(paths).all():
        raise ValueError("Incomplete five-session path")
    delta = np.round((paths[:, -1] - paths[:, 0]) / paths[:, 0], 10)
    independent = (delta > -.03).astype(int) + (delta >= .02).astype(int)
    if not np.array_equal(independent, labels):
        raise ValueError("Bad target")


def inputs_ok(x):
    seq_ok = x[SEQ].notna().all(axis=1).rolling(LENGTH).sum().eq(LENGTH)
    return x[COLUMNS].notna().all(axis=1) & seq_ok
