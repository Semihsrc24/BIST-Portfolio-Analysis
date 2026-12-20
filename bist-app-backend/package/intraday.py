"""Trading-day-local bars. Timestamps identify the left edge of the five-minute interval."""
from pathlib import Path

import numpy as np
import pandas as pd

from .symbols import ISTANBUL, DELISTED, CHANGES

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/intraday"
MODEL = ROOT / "saved_models/intraday"
REPORT = ROOT / "reports/intraday"
WINDOW = 50
N = 96
OHLCV = ["open", "high", "low", "close", "volume"]
STEPS = ["ret", "gap", "body", "span", "position", "log_volume", "price", "slot"]


def clean(raw, code, days):
    z = raw[["time",*OHLCV]].copy()
    z["time"] = pd.to_datetime(z.time, utc=True, errors="coerce",format="mixed").dt.tz_convert(ISTANBUL).dt.tz_localize(None)
    z[OHLCV] = z[OHLCV].apply(pd.to_numeric,errors="coerce")
    audit = {"raw":len(z)}

    def exclude(key, bad):
        nonlocal z
        audit[key] = int(bad.sum())
        z = z.loc[~bad].copy()

    exclude("invalid_time",z.time.isna())
    exclude("duplicate",z.duplicated())
    exclude("conflicting_time",z.time.duplicated(keep=False))
    t = z.time
    exclude("outside_session", (t.dt.hour<10)|(t.dt.hour>=18)|(t.dt.minute%5!=0)
            |(t!=t.dt.floor("5min"))|~t.dt.normalize().isin(days))
    end = CHANGES.get(code,{}).get("date") or DELISTED.get(code)
    if end:
        exclude("retired", z.time>=pd.Timestamp(end))
    exclude("invalid_price", ~np.isfinite(z[OHLCV]).all(axis=1)|(z[OHLCV[:4]]<=0).any(axis=1)
            |(z.high<z[["open","close","low"]].max(axis=1))|(z.low>z[["high","open","close"]].min(axis=1)))
    exclude("nonpositive_volume",z.volume<=0)
    z = z.sort_values("time").set_index("time")
    # Count large moves for review; they are not label-based exclusions.
    z.close = z.close.round(4)
    audit["flagged_moves"] = int(((z.close.pct_change(fill_method=None).abs()>.08)
                                  & (z.index.to_series().diff()==pd.Timedelta(minutes=5))).sum())
    audit["usable"] = len(z)
    return z, audit


def timeline(days):
    return pd.DatetimeIndex(np.repeat(days.values, N) +
        np.tile(np.arange(N)*5+600,len(days)).astype("timedelta64[m]"))


def features(bars):
    """Input has exactly N slots per day. Empty slots remain NaN, including on half-days."""
    c = bars.close
    slot = np.arange(len(bars))%N
    prev = c.shift().mask(slot==0)
    spread = bars.high-bars.low
    position = ((c-bars.low)/spread).mask(spread==0,.5)
    logvol = np.log1p(bars.volume)
    seq = pd.DataFrame(dict(ret=c/prev-1, gap=bars.open/prev-1, body=c/bars.open-1, span=spread/c,
                            position=position, log_volume=logvol,price=c,slot=slot/(N-1)),index=c.index)
    x = seq[["ret","gap","body","span","position","slot"]].copy()
    ret = seq.ret
    change = c.diff()
    for k in (3,10,25,49):
        x[f"return_{k}"] = c/c.shift(k)-1
        x[f"risk_{k}"] = ret.rolling(k).std()
        x[f"flat_{k}"] = (change==0).rolling(k).mean()
        x[f"gain_{k}"] = (change>0).rolling(k).mean()
    for k in (5,20,50):
        x[f"activity_{k}"] = logvol-logvol.rolling(k).mean()
        x[f"range_{k}"] = seq.span.rolling(k).mean()
        x[f"sma_{k}"] = c/c.rolling(k).mean()-1
    x["wma10"] = c/(sum((10-i)*c.shift(i) for i in range(10))/55)-1
    x["vwap50"] = c/((c*bars.volume).rolling(50).sum()/bars.volume.rolling(50).sum())-1
    x["drawdown"] = c/c.rolling(50).max()-1
    x["rise"] = c/c.rolling(50).min()-1
    x["tick_proxy"] = change.abs().rolling(49).mean()/c
    ok = (slot>=WINDOW-1) & (c.rolling(WINDOW).count()==WINDOW)
    x = x.replace([np.inf,-np.inf],np.nan)
    ok &= x.notna().all(axis=1)
    # The first step's return and gap are explicitly reset when constructing each window.
    seq = seq[STEPS].to_numpy(np.float32)
    return x,seq,ok.to_numpy()


def five_minute_labels(bars,ok):
    c = bars.close.to_numpy()
    pos = np.arange(len(c))
    nxt = np.roll(c,-1)
    usable = ok & (pos%N<N-1) & np.isfinite(nxt)
    idx = np.flatnonzero(usable)
    if not ((bars.index[idx+1]-bars.index[idx])==pd.Timedelta(minutes=5)).all():
        raise ValueError("Label crosses an unobserved interval")
    y = np.sign(nxt[idx]-c[idx]).astype(np.int8)+1
    delta = nxt[idx]/c[idx]-1
    if not np.array_equal(y, np.select([delta<0,delta>0],[0,2],default=1)):
        raise ValueError("Target mismatch")
    return idx,y,delta
