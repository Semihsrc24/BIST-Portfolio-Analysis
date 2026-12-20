"""V4: Weekly (5-session) and bi-weekly (10-session) cross-sectional ranking on daily BIST bars.

Pure array functions, zero leakage by construction:
- Features at session t use only sessions <= t (cross-sectional features use only day t).
- Execution buys at next session's open (open[t+1]) and exits at open[t+1+h], so consecutive
  non-overlapping rebalances chain cleanly and held stocks pay zero turnover cost across periods.
- Partitions match V2's 2025-2026 holdout with strict outcome-date purging across boundaries.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .v3 import side_cost as tick_side_cost

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/v2/prices.csv.gz"
CALENDAR = ROOT / "data/v2/calendar.csv"
DATA = ROOT / "data/v4"
MODEL = ROOT / "saved_models/v4"
REPORT = ROOT / "reports/v4"

# V4 is a research ranker. Passing relative validation criteria does not authorize trades.
TRADING_ENABLED = False
HORIZON = 5                 # 1 trading week (5 sessions)
ALT_HORIZON = 10            # 2 trading weeks (10 sessions) for comparison
LIQUID = 100                # top-100 most liquid BIST stocks by trailing 20-day TL turnover
MIN_STOCKS = 50             # minimum filled stocks on a day for cross-sectional mean
WARMUP_DAYS = 60            # first 60 sessions warm up rolling indicators
DEFAULT_SIDE_COST = .0015   # conservative 15 bps/side (30 bps round-trip)

VALID_START = "2023-01-01"  # train: exit_date < 2023-01-01 (2000 - 2022)
TEST_START = "2025-01-01"   # valid: date >= 2023-01-01 and exit_date < 2025-01-01 (2023 - 2024)
                            # test : date >= 2025-01-01 (2025 - 2026, matches V2 holdout)


def panel(prices_df, calendar_days):
    """Pivot clean daily OHLCV dataframe onto the common exchange calendar (S, T)."""
    days = pd.DatetimeIndex(calendar_days).sort_values().unique()
    codes = sorted(prices_df["symbol"].unique())
    g = {}
    for col in ("open", "high", "low", "close", "volume"):
        piv = prices_df.pivot(index="symbol", columns="date", values=col)
        piv = piv.reindex(index=codes, columns=days)
        g[col] = piv.to_numpy(dtype=np.float64)
    return codes, days, g


def _shift(x, k):
    out = np.full_like(x, np.nan)
    if k < x.shape[1]:
        out[:, k:] = x[:, :-k]
    return out


def _roll(x, k, how, min_periods=None):
    mp = k if min_periods is None else min_periods
    return getattr(pd.DataFrame(x.T).rolling(k, min_periods=mp), how)().to_numpy().T


def _cs_mean(x, mask):
    v = np.where(mask & np.isfinite(x), x, np.nan)
    count = np.isfinite(v).sum(0)
    with np.errstate(invalid="ignore"):
        mean = np.nansum(v, 0) / np.maximum(count, 1)
    return np.where(count > 0, mean, np.nan)


def _cs_std(x, mask):
    v = np.where(mask & np.isfinite(x), x, np.nan)
    return pd.DataFrame(v).std(axis=0).to_numpy()


def _cs_rank(x, mask):
    v = np.where(mask & np.isfinite(x), x, np.nan)
    return pd.DataFrame(v).rank(axis=0, pct=True).to_numpy()


def features(g):
    """Return (names, dict name -> (S, T) float32). Strictly causal at every session t."""
    O, H, L, C, V = g["open"], g["high"], g["low"], g["close"], g["volume"]
    S, T = C.shape
    traded = np.isfinite(C) & (C > 0)
    t_arr = np.arange(T)
    last = np.maximum.accumulate(np.where(traded, t_arr[None, :], -1), axis=1)
    rows = np.arange(S)[:, None]
    cf = np.where(last >= 0, C[rows, np.maximum(last, 0)], np.nan)
    since = np.where(last >= 0, t_arr[None, :] - last, np.nan)

    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = C / _shift(C, 1) - 1.
        lr = np.log(cf / _shift(cf, 1))
        gap = O / _shift(C, 1) - 1.
        body = C / O - 1.
        span = (H - L) / C
        pos = np.where(H > L, (C - L) / (H - L), .5)
        pos = np.where(traded, pos, np.nan)

        f = {
            "since_trade": np.minimum(since, 20.),
            "gap_1d": gap,
            "body_1d": body,
            "span_1d": span,
            "pos_1d": pos,
            "gap_mean_20": _roll(np.abs(gap), 20, "mean", min_periods=10),
            "span_mean_20": _roll(span, 20, "mean", min_periods=10),
        }

        # Multi-horizon returns: short-term reversal (1-10d) + medium/long momentum (20-250d)
        for k in (1, 2, 3, 5, 10, 20, 60, 120, 250):
            f[f"ret_{k}d"] = cf / _shift(cf, k) - 1.
        # Classic 12-1 momentum (skips most recent month to avoid short-term reversal)
        f["mom_12_1"] = _shift(cf, 20) / _shift(cf, 250) - 1.

        # Volatility, downside risk, and drawdown/range geometry
        for k, mp in ((5, 5), (20, 15), (60, 40), (120, 80)):
            f[f"vol_{k}d"] = _roll(lr, k, "std", min_periods=mp)
        f["vol_ratio_5_60"] = f["vol_5d"] / np.maximum(f["vol_60d"], 1e-4)
        down_sq = np.where(np.isfinite(lr), np.minimum(lr, 0.) ** 2, np.nan)
        f["downside_vol_20"] = np.sqrt(_roll(down_sq, 20, "mean", min_periods=15))

        for k, mp in ((60, 40), (250, 120)):
            lo = _roll(cf, k, "min", min_periods=mp)
            hi = _roll(cf, k, "max", min_periods=mp)
            f[f"range_pos_{k}"] = np.where(hi > lo, (cf - lo) / (hi - lo), .5)
            if k == 60:
                f["max_dd_60"] = cf / hi - 1.

        # Moving averages, RSI, win-rate, and risk-adjusted momentum
        for k, mp in ((10, 10), (20, 15), (60, 40), (200, 120)):
            f[f"sma_{k}"] = cf / _roll(cf, k, "mean", min_periods=mp) - 1.
        gain14 = _roll(np.where(np.isfinite(r1), np.maximum(r1, 0.), np.nan), 14, "sum", min_periods=10)
        move14 = _roll(np.where(np.isfinite(r1), np.abs(r1), np.nan), 14, "sum", min_periods=10)
        f["rsi_14"] = np.where(move14 > 0, gain14 / move14, .5)
        f["up_share_20"] = _roll(np.where(np.isfinite(r1), (r1 > 0).astype(float), np.nan), 20, "mean", min_periods=15)
        f["sharpe_20"] = f["ret_20d"] / (np.maximum(f["vol_20d"], 1e-4) * np.sqrt(20.))
        f["sharpe_60"] = f["ret_60d"] / (np.maximum(f["vol_60d"], 1e-4) * np.sqrt(60.))

        # Liquidity & Amihud illiquidity (TL turnover)
        turnover = np.where(traded & np.isfinite(V) & (V > 0), C * V, np.nan)
        t20 = _roll(turnover, 20, "mean", min_periods=10)
        t5 = _roll(turnover, 5, "mean", min_periods=3)
        f["log_turnover_20"] = np.log1p(np.maximum(t20, 0.))
        f["turnover_ratio_5_20"] = np.log1p(np.maximum(t5, 0.)) - f["log_turnover_20"]
        logv = np.where(traded & np.isfinite(V), np.log1p(np.maximum(V, 0.)), np.nan)
        f["vol_z_20"] = logv - _roll(logv, 20, "mean", min_periods=10)
        amihud = np.where(np.isfinite(r1) & (turnover > 0), np.abs(r1) / (turnover / 1e6), np.nan)
        f["amihud_20"] = np.log1p(_roll(amihud, 20, "mean", min_periods=10))

        # Cross-sectional market regime & dispersion (strictly day t only)
        mkt1 = _cs_mean(r1, traded)
        for k in (1, 5, 20):
            f[f"mkt_ret_{k}d"] = np.broadcast_to(_cs_mean(f[f"ret_{k}d"], traded), (S, T))
        f["mkt_vol_20d"] = np.broadcast_to(pd.Series(mkt1).rolling(20, min_periods=15).std().to_numpy(), (S, T))
        f["breadth_5d"] = np.broadcast_to(_cs_mean((f["ret_5d"] > 0).astype(float), traded & np.isfinite(f["ret_5d"])), (S, T))
        f["breadth_20d"] = np.broadcast_to(_cs_mean((f["ret_20d"] > 0).astype(float), traded & np.isfinite(f["ret_20d"])), (S, T))
        f["disp_5d"] = np.broadcast_to(_cs_std(f["ret_5d"], traded), (S, T))

        # Cross-sectional excess returns & percentile ranks (inflation/regime invariant across 2000-2026)
        for k in ("ret_1d", "ret_5d", "ret_20d", "ret_60d"):
            f["ex_" + k] = f[k] - _cs_mean(f[k], traded)
        for k in ("ret_1d", "ret_5d", "ret_20d", "ret_60d", "mom_12_1",
                  "vol_20d", "vol_60d", "log_turnover_20", "range_pos_250", "amihud_20"):
            f["rank_" + k] = _cs_rank(f[k], traded)

    names = list(f)
    out = {}
    for k, v in f.items():
        v = np.asarray(v, np.float32)
        out[k] = np.where(np.isinf(v), np.float32(np.nan), v)
    return names, out


def targets(g, turnover_20, h=HORIZON):
    """Open-to-open holding return: buy open[t+1], exit open[t+1+h].

    Returns market-relative excess returns across all filled stocks (`excess`) and
    across the trailing top-LIQUID tradable universe (`excess_liq`).
    """
    O, C = g["open"], g["close"]
    S, T = C.shape
    traded = np.isfinite(C) & (C > 0)
    entry = np.full((S, T), np.nan)
    entry[:, :-1] = O[:, 1:]
    exit_ = np.full((S, T), np.nan)
    if h + 1 < T:
        exit_[:, :-(h + 1)] = O[:, h + 1:]

    # Liquid universe at day t: top LIQUID stocks by causal trailing 20-day turnover
    liq_rank = pd.DataFrame(np.where(traded & np.isfinite(turnover_20), turnover_20, np.nan)).rank(
        axis=0, ascending=False, method="first").to_numpy()
    is_liquid = np.isfinite(liq_rank) & (liq_rank <= LIQUID)

    t_arr = np.arange(T)
    eligible = traded & (t_arr >= WARMUP_DAYS)[None, :] & (t_arr + h + 1 < T)[None, :]
    filled = eligible & np.isfinite(entry) & (entry > 0) & np.isfinite(exit_) & (exit_ > 0)

    with np.errstate(invalid="ignore", divide="ignore"):
        fwd = np.where(filled, exit_ / entry - 1., np.nan)
        # Guard against rare split/provider corruptions (>300% or <-80% in a week)
        bad = filled & ((fwd > 3.0) | (fwd < -0.8))
        filled &= ~bad
        fwd = np.where(filled, fwd, np.nan)
        tick_rt = np.where(filled, tick_side_cost(entry) + tick_side_cost(exit_), np.nan)

    count_all = filled.sum(0)
    mkt_all = np.where(count_all >= MIN_STOCKS, _cs_mean(fwd, filled), np.nan)
    excess_all = fwd - mkt_all

    filled_liq = filled & is_liquid
    count_liq = filled_liq.sum(0)
    mkt_liq = np.where(count_liq >= min(MIN_STOCKS, LIQUID // 2), _cs_mean(fwd, filled_liq), np.nan)
    excess_liq = fwd - mkt_liq

    eligible &= (count_all >= MIN_STOCKS)[None, :]
    return dict(
        eligible=eligible,
        filled=filled & eligible,
        is_liquid=is_liquid & eligible,
        fwd=fwd,
        excess=excess_all,
        excess_liq=excess_liq,
        market=np.broadcast_to(mkt_all, (S, T)),
        market_liq=np.broadcast_to(mkt_liq, (S, T)),
        entry=entry,
        exit=exit_,
        tick_rt=tick_rt,
    )


def partition(dates, exit_dates):
    """Strict chronological split with outcome-date purging so no target crosses a boundary."""
    d = np.asarray(dates, "datetime64[D]")
    e = np.asarray(exit_dates, "datetime64[D]")
    v_start = np.datetime64(VALID_START)
    t_start = np.datetime64(TEST_START)
    return {
        "train": np.flatnonzero(e < v_start),
        "valid": np.flatnonzero((d >= v_start) & (e < t_start)),
        "test": np.flatnonzero(d >= t_start),
    }


def backtest_hysteresis(rows, score, top, keep=None, horizon=HORIZON, side_cost=DEFAULT_SIDE_COST,
                        use_tick_cost=False, phase=0, universe="liquid"):
    """Non-overlapping open-to-open portfolio with no-trade buffer (hysteresis).

    At each rebalance day t_k (every `horizon` sessions starting from offset `phase`):
      - Investable universe = active liquid stocks (if universe=='liquid') with finite score.
      - Rank stocks by score descending (1 = best).
      - Keep any currently held stock still in the investable universe with rank <= `keep`.
      - Sell held stocks that fell below `keep` or left the universe; fill empty slots up to `top`
        with highest-ranked unheld stocks.
      - Cost is charged ONLY on traded weight (turnover), never on kept positions.
    """
    keep = top if keep is None else max(top, keep)
    df = pd.DataFrame(dict(
        t=rows["t"], s=rows["s"], date=rows["date"], liq=rows["is_liquid"],
        filled=rows["filled"], fwd=rows["fwd"], tick_rt=rows["tick_rt"], score=score,
    ))
    if universe == "liquid":
        df = df[df["liq"]]
    df = df[np.isfinite(df["score"])]
    unique_t = np.sort(df["t"].unique())
    if len(unique_t) <= phase:
        return pd.DataFrame(), pd.DataFrame()
    rebal_t = []
    next_t = int(unique_t[phase])
    for t_val in unique_t[phase:]:
        if int(t_val) >= next_t:
            rebal_t.append(int(t_val))
            next_t = int(t_val) + horizon
    by_t = {int(t): g for t, g in df[df["t"].isin(rebal_t)].groupby("t")}

    held = set()
    strat_recs, bench_recs = [], []
    prev_bench = set()

    for t in rebal_t:
        g = by_t.get(int(t))
        if g is None or len(g) < top:
            continue
        g = g.sort_values("score", ascending=False).reset_index(drop=True)
        g["rank"] = np.arange(1, len(g) + 1)
        by_s = {int(r.s): r for r in g.itertuples(index=False)}
        date_val = g["date"].iloc[0]

        # Apply hysteresis: retain held stocks ranked <= keep
        kept = {s for s in held if s in by_s and by_s[s].rank <= keep}
        sold = held - kept
        need = max(0, top - len(kept))
        bought = set()
        for r in g.itertuples(index=False):
            if len(bought) >= need:
                break
            if int(r.s) not in kept:
                bought.add(int(r.s))
        new_held = kept | bought

        # Turnover: one-way fraction replaced (0 = no change, 1 = full replacement)
        n_pos = max(len(new_held), 1)
        sold_w = len(sold) / max(len(held), 1) if held else 0.0
        bought_w = len(bought) / n_pos
        turnover = 0.5 * (sold_w + bought_w) if held else 0.5 * bought_w

        # Period gross return and exact cost on traded legs
        gross_list, cost_total = [], 0.0
        for s in new_held:
            r = by_s[s]
            gross_list.append(float(r.fwd) if r.filled else 0.0)
            if s in bought and r.filled:
                c_one = (0.5 * float(r.tick_rt)) if use_tick_cost else float(side_cost)
                cost_total += c_one / n_pos
        for s in sold:
            if s in by_s and by_s[s].filled:
                c_one = (0.5 * float(by_s[s].tick_rt)) if use_tick_cost else float(side_cost)
            else:
                c_one = float(side_cost)
            cost_total += c_one / max(len(held), 1)

        gross_ret = float(np.mean(gross_list)) if gross_list else 0.0
        strat_recs.append(dict(t=int(t), date=date_val, gross=gross_ret, cost=cost_total,
                               net=gross_ret - cost_total, turnover=turnover, holdings=len(new_held)))
        held = new_held

        # Equal-weight investable universe benchmark (with exact entry/exit turnover cost)
        cur_bench = set(by_s.keys())
        b_filled = [float(r.fwd) if r.filled else 0.0 for r in g.itertuples(index=False)]
        b_gross = float(np.mean(b_filled))
        if not prev_bench:
            b_cost = (0.5 * float(g.loc[g.filled, "tick_rt"].mean()) if use_tick_cost else float(side_cost))
            b_turn = 0.5
        else:
            b_sold = len(prev_bench - cur_bench) / len(prev_bench)
            b_bought = len(cur_bench - prev_bench) / len(cur_bench)
            b_turn = 0.5 * (b_sold + b_bought)
            avg_one = (0.5 * float(g.loc[g.filled, "tick_rt"].mean()) if use_tick_cost else float(side_cost))
            b_cost = (b_sold + b_bought) * avg_one
        bench_recs.append(dict(t=int(t), date=date_val, gross=b_gross, cost=b_cost,
                               net=b_gross - b_cost, turnover=b_turn, holdings=len(cur_bench)))
        prev_bench = cur_bench

    return pd.DataFrame(strat_recs), pd.DataFrame(bench_recs)


def perf_summary(strat, bench=None, horizon=HORIZON):
    """Annualized risk/return summary assuming 252 trading sessions per year."""
    if strat.empty:
        return dict(periods=0)
    net = strat["net"].to_numpy(float)
    gross = strat["gross"].to_numpy(float)
    ppy = 252.0 / horizon
    curve = np.cumprod(1.0 + net)
    gcurve = np.cumprod(1.0 + gross)
    peak = np.maximum.accumulate(np.r_[1.0, curve])[1:]
    ann_vol = float(net.std(ddof=1) * np.sqrt(ppy)) if len(net) > 1 else 0.0
    ann_ret = float(curve[-1] ** (ppy / len(net)) - 1.0) if curve[-1] > 0 else -1.0
    sharpe = float((net.mean() * ppy) / ann_vol) if ann_vol > 1e-9 else 0.0
    out = dict(
        periods=int(len(net)),
        mean_net_bps=float(net.mean() * 1e4),
        mean_gross_bps=float(gross.mean() * 1e4),
        mean_cost_bps=float(strat["cost"].mean() * 1e4),
        mean_turnover=float(strat["turnover"].mean()),
        hit_rate=float((net > 0).mean()),
        total_net=float(curve[-1] - 1.0),
        total_gross=float(gcurve[-1] - 1.0),
        cagr_net=ann_ret,
        ann_vol=ann_vol,
        sharpe=sharpe,
        max_drawdown=float((curve / peak - 1.0).min()),
    )
    if bench is not None and len(bench) == len(strat):
        bnet = bench["net"].to_numpy(float)
        bgross = bench["gross"].to_numpy(float)
        bcurve = np.cumprod(1.0 + bnet)
        bgcurve = np.cumprod(1.0 + bgross)
        active = net - bnet
        te = float(active.std(ddof=1) * np.sqrt(ppy)) if len(active) > 1 else 0.0
        out.update(
            bench_total_net=float(bcurve[-1] - 1.0),
            bench_total_gross=float(bgcurve[-1] - 1.0),
            excess_total_net=float(curve[-1] - bcurve[-1]),
            active_mean_bps=float(active.mean() * 1e4),
            beat_bench_rate=float((active > 0).mean()),
            info_ratio=float((active.mean() * ppy) / te) if te > 1e-9 else 0.0,
        )
    return out
