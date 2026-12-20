"""V3: market-relative 60-minute ranking on 5-minute BIST bars.

Question answered: "Over the next 60 minutes, will this stock beat the average BIST stock?"
Everything here is a pure function of arrays. Features at bar t only use bars <= t
(cross-sectional features only use other stocks at the same bar t). Targets never cross
a session boundary. See reports/v3/README.md for the design and AGENTS.md for handoff notes.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .intraday import N, OHLCV, clean, timeline

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/intraday/forward"   # per-symbol 5-minute Yahoo bars, 25 Sep - 17 Dec 2026
DATA = ROOT / "data/intraday/v3"
MODEL = ROOT / "saved_models/v3"
REPORT = ROOT / "reports/v3"

H = 12                      # holding period in 5-minute bars (60 minutes)
COMMISSION = .0005          # 5 bps per side, same assumption as reports/forward
MIN_STOCKS = 30             # minimum filled stocks per bar for a market average
WARMUP_DAYS = 2             # first sessions only provide history
REBALANCE = tuple(range(H - 1, N - H, H))   # slots 11,23,...,83: non-overlapping 60-min trades
LIQUID = 150                # backtest universe: most liquid stocks by prior 5-day turnover

# Session dates, not timestamps. A row belongs to the session of its decision bar.
TRAIN_END = "2026-11-02"    # train:      25 Sep - 30 Oct (first two sessions are warm-up)
VALID_END = "2026-11-23"    # validation: 2 Nov - 20 Nov   (model and policy selection)
TEST_END = "2026-12-16"     # test:       23 Nov - 15 Dec  (scored once, after freezing)
                            # forward:    16 Dec - 17 Dec  (never used by any earlier step)

# Borsa Istanbul equity price steps.
_BOUNDS = [20, 50, 100, 250, 500, 1000, 2500]
_STEPS = [.01, .02, .05, .1, .25, .5, 1., 2.5]


def tick_size(price):
    p = np.asarray(price, float)
    return np.select([p < b for b in _BOUNDS], _STEPS[:-1], _STEPS[-1])


def side_cost(price):
    """Commission plus half a price step, as a fraction of the traded price."""
    p = np.asarray(price, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return COMMISSION + .5 * tick_size(p) / p


def partition(dates):
    d = np.asarray(dates, "datetime64[D]")
    return {"train": np.flatnonzero(d < np.datetime64(TRAIN_END)),
            "valid": np.flatnonzero((d >= np.datetime64(TRAIN_END)) & (d < np.datetime64(VALID_END))),
            "test": np.flatnonzero((d >= np.datetime64(VALID_END)) & (d < np.datetime64(TEST_END))),
            "forward": np.flatnonzero(d >= np.datetime64(TEST_END))}


def grid(frames, days):
    """Clean every symbol and align it to N five-minute slots per session (NaN = no trade)."""
    stamps = timeline(days)
    codes = sorted(frames)
    out = {k: np.full((len(codes), len(stamps)), np.nan) for k in OHLCV}
    audit = {}
    for i, code in enumerate(codes):
        bars, stats = clean(frames[code], code, days)
        for k, v in stats.items():
            audit[k] = audit.get(k, 0) + int(v)
        aligned = bars.reindex(stamps)
        for k in OHLCV:
            out[k][i] = aligned[k].to_numpy(float)
    return codes, stamps, out, audit


# ---------------------------------------------------------------- helpers
def _shift(x, k):
    """Shift right along time (axis 1). Result at t is x[t-k]."""
    out = np.full_like(x, np.nan)
    out[:, k:] = x[:, :-k]
    return out


def _roll(x, k, how):
    return getattr(pd.DataFrame(x.T).rolling(k, min_periods=k), how)().to_numpy().T


def _cs_mean(x, mask):
    v = np.where(mask & np.isfinite(x), x, np.nan)
    count = np.isfinite(v).sum(0)
    with np.errstate(invalid="ignore"):
        mean = np.nansum(v, 0) / np.maximum(count, 1)
    return np.where(count > 0, mean, np.nan)


def _cs_rank(x, mask):
    v = np.where(mask & np.isfinite(x), x, np.nan)
    return pd.DataFrame(v).rank(axis=0, pct=True).to_numpy()


def _per_day(x, s, d):
    return np.repeat(x.reshape(s, d), N, axis=1)


def features(g):
    """Return (names, dict name -> (S, T) float32). Causal by construction."""
    C, O, V = g["close"], g["open"], g["volume"]
    S, T = C.shape
    D = T // N
    traded = np.isfinite(C)
    t = np.arange(T)
    slot = t % N
    last = np.maximum.accumulate(np.where(traded, t[None, :], -1), axis=1)
    rows = np.arange(S)[:, None]
    cf = np.where(last >= 0, C[rows, np.maximum(last, 0)], np.nan)       # last traded price
    since = np.where(last >= 0, t[None, :] - last, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.log(cf / _shift(cf, 1))
        f = {"slot": np.broadcast_to(slot / (N - 1), (S, T)),
             "since_trade": np.minimum(since, 2 * N),
             "rel_tick": tick_size(cf) / cf}
        for k in (1, 3, 6, 12, 24, 48):
            f[f"ret_{k}"] = cf / _shift(cf, k) - 1
        for k in (12, 48):
            f[f"vol_{k}"] = _roll(lr, k, "std")
            f[f"flat_{k}"] = _roll((lr == 0).astype(float), k, "mean")
            f[f"sma_{k}"] = cf / _roll(cf, k, "mean") - 1
        logv = np.log1p(np.nan_to_num(V))
        base = _roll(logv, 48, "mean")
        f["act_1"] = logv - base
        f["act_12"] = _roll(logv, 12, "mean") - base
        lo, hi = _roll(cf, 48, "min"), _roll(cf, 48, "max")
        f["range_pos_48"] = np.where(hi > lo, (cf - lo) / (hi - lo), .5)

        # Session-level context. Day d only sees days < d, plus today's bars <= t.
        dc = cf[:, N - 1::N]                                       # (S, D) last price of each day
        prev = _shift(dc, 1)
        traded3 = traded.reshape(S, D, N)
        first = traded3.argmax(2)
        has = traded3.any(2)
        day_open = np.take_along_axis(O.reshape(S, D, N), first[..., None], 2)[..., 0]
        day_open = np.where(has, day_open, np.nan)
        known = has[..., None] & (np.arange(N)[None, None, :] >= first[..., None])
        known = known.reshape(S, T)
        open_b = _per_day(day_open, S, D)
        f["since_open"] = np.where(known, cf / open_b - 1, np.nan)
        f["gap_today"] = np.where(known, open_b / _per_day(prev, S, D) - 1, np.nan)
        f["vs_prev_close"] = cf / _per_day(prev, S, D) - 1
        vol3 = np.nan_to_num(V).reshape(S, D, N)
        daily_volume = vol3.sum(2)
        avg5 = _shift(_roll(daily_volume, 5, "mean"), 1)
        f["cumvol_ratio"] = vol3.cumsum(2).reshape(S, T) / _per_day(avg5, S, D)
        turnover = np.nansum((C * np.nan_to_num(V)).reshape(S, D, N), 2)
        f["log_turnover5"] = _per_day(np.log1p(_shift(_roll(turnover, 5, "mean"), 1)), S, D)
        for k in (1, 5, 20):
            f[f"ret_{k}d"] = _per_day(prev / _shift(dc, k + 1) - 1, S, D)
        f["day_vol_20"] = _per_day(_shift(_roll(np.log(dc / prev), 20, "std"), 1), S, D)

    # Cross-sectional context: only stocks that traded in the same bar.
    mask = traded
    mkt1 = _cs_mean(lr, mask)
    for k in (1, 12, 48):
        f[f"mkt_ret_{k}"] = np.broadcast_to(_cs_mean(f[f"ret_{k}"], mask), (S, T))
    f["mkt_since_open"] = np.broadcast_to(_cs_mean(f["since_open"], mask), (S, T))
    f["mkt_vol_48"] = np.broadcast_to(pd.Series(mkt1).rolling(48, min_periods=48).std().to_numpy(), (S, T))
    f["breadth_12"] = np.broadcast_to(_cs_mean((f["ret_12"] > 0).astype(float), mask & np.isfinite(f["ret_12"])), (S, T))
    for k in ("ret_3", "ret_12", "ret_48", "since_open", "ret_1d"):
        f["ex_" + k] = f[k] - _cs_mean(f[k], mask)
    for k in ("ret_12", "ret_48", "since_open"):
        f["rank_" + k] = _cs_rank(f[k], mask)
    names = list(f)
    # Divisions by a zero volume or turnover history become missing values, never +-inf.
    out = {}
    for k, v in f.items():
        v = np.asarray(v, np.float32)
        out[k] = np.where(np.isinf(v), np.float32(np.nan), v)
    return names, out


def targets(g, h=H):
    """Buy at the next bar's open, sell at the last price of bar t+h, same session only."""
    C, O = g["close"], g["open"]
    S, T = C.shape
    t = np.arange(T)
    traded = np.isfinite(C)
    last = np.maximum.accumulate(np.where(traded, t[None, :], -1), axis=1)
    cf = np.where(last >= 0, C[np.arange(S)[:, None], np.maximum(last, 0)], np.nan)
    entry = np.full((S, T), np.nan)
    entry[:, :-1] = O[:, 1:]
    exit_ = np.full((S, T), np.nan)
    exit_[:, :-h] = cf[:, h:]
    same = (t % N) + h <= N - 1
    eligible = traded & same[None, :]                       # decision is possible at t
    filled = eligible & np.isfinite(entry) & np.isfinite(exit_)
    with np.errstate(invalid="ignore", divide="ignore"):
        fwd = np.where(filled, exit_ / entry - 1, np.nan)
        cost = np.where(filled, side_cost(entry) + side_cost(exit_), np.nan)
    count = filled.sum(0)
    market = _cs_mean(fwd, filled)
    market = np.where(count >= MIN_STOCKS, market, np.nan)
    excess = fwd - market
    eligible &= (count >= MIN_STOCKS)[None, :] & (t >= WARMUP_DAYS * N)[None, :]
    return dict(eligible=eligible, filled=filled & eligible, fwd=fwd, excess=excess, cost=cost,
                market=np.broadcast_to(market, (S, T)), entry=entry)


def group_rank(score, groups):
    """Percentile rank of score within each decision bar."""
    return pd.Series(score).groupby(groups).rank(pct=True).to_numpy()


def backtest(rows, score, top, threshold=None):
    """Non-overlapping 60-minute long-only trades at REBALANCE slots.

    rows: dict of 1-D arrays for eligible decisions (t, slot, turnover, fwd, cost, filled).
    Universe at each bar = LIQUID most liquid stocks by prior 5-day turnover.
    If threshold is set, only stocks with score >= threshold are held (up to `top`); bars
    with no qualifying stock stay in cash.
    A selected stock whose next bar does not trade is an unfilled order: zero return, no cost.
    """
    frame = pd.DataFrame(dict(t=rows["t"], slot=rows["slot"], liq=rows["turnover"], score=score,
                              gross=np.where(rows["filled"], rows["fwd"], 0.),
                              cost=np.where(rows["filled"], rows["cost"], 0.)))
    frame = frame[frame.slot.isin(REBALANCE) & np.isfinite(frame.liq)]
    frame = frame[frame.groupby("t").liq.rank(ascending=False, method="first") <= LIQUID]
    cand = frame if threshold is None else frame[frame.score >= threshold]
    pick = cand[cand.groupby("t").score.rank(ascending=False, method="first") <= top]
    strat = pick.groupby("t").agg(gross=("gross", "mean"), cost=("cost", "mean"))
    bench = frame.groupby("t").agg(gross=("gross", "mean"), cost=("cost", "mean"))
    strat["net"] = strat.gross - strat.cost
    bench["net"] = bench.gross - bench.cost
    return strat, bench


def liquid_mask(rows, top=LIQUID):
    """True for the `top` most liquid stocks by prior 5-day turnover in each decision bar."""
    s = pd.Series(np.where(np.isfinite(rows["turnover"]), rows["turnover"], np.nan))
    rank = s.groupby(rows["t"]).rank(ascending=False, method="first").to_numpy()
    return np.isfinite(rank) & (rank <= top)


def summary(series):
    s = np.asarray(series, float)
    if not len(s):
        return dict(trades=0)
    curve = np.cumprod(1 + s)
    peak = np.maximum.accumulate(np.r_[1., curve])[1:]
    return dict(trades=int(len(s)), mean_bps=float(s.mean() * 1e4), hit_rate=float((s > 0).mean()),
                total_return=float(curve[-1] - 1), max_drawdown=float((curve / peak - 1).min()))
