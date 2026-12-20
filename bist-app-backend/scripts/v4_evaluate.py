"""Single-shot out-of-sample evaluation of frozen V4 on 2025-2026 (matches V2 holdout).

Verifies SHA-256 hash of saved_models/v4/model.txt and exact feature columns before scoring.
Reports:
- All-stock and Liquid-100 ranking metrics (model vs 4 classic baselines vs random)
- All-phase average and phase-0 hysteresis portfolio backtest (vs Liquid-100 equal-weight benchmark)
- Hysteresis ablation (frozen keep buffer vs no-buffer full rebalance)
- Transaction-cost sensitivity (exact BIST tick+commission, 10 / 15 / 25 bps per side)
- Calendar-year breakdown (2025 vs 2026) and top-15 feature importances
"""
import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from package.v2 import DATA as V2_DATA
from package.v4 import (DEFAULT_SIDE_COST, MODEL, REPORT, backtest_hysteresis,
                        partition, perf_summary)
from .v4_train import (BASELINES, baseline_score, load_data,
                       phase_avg_backtest, rank_metrics, subset, x_for)


def macro_benchmarks(start_date, end_date):
    out = {}
    for key, fname in (("xu100", "bist.csv"), ("usdtry", "usd.csv"), ("gold_try", "gold.csv")):
        p = V2_DATA / fname
        if not p.exists():
            continue
        df = pd.read_csv(p, parse_dates=["date"]).sort_values("date")
        sub = df[(df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))]
        if len(sub) >= 2:
            c0, c1 = float(sub["Close"].iloc[0]), float(sub["Close"].iloc[-1])
            out[key] = dict(start=str(sub["date"].iloc[0].date()), end=str(sub["date"].iloc[-1].date()),
                            start_val=c0, end_val=c1, total_return=c1 / c0 - 1.0)
    return out


def yearly_breakdown(strat, bench, horizon):
    if strat.empty:
        return {}
    s = strat.copy()
    b = bench.copy()
    s["year"] = pd.to_datetime(s["date"]).dt.year
    b["year"] = pd.to_datetime(b["date"]).dt.year
    out = {}
    for yr, sg in s.groupby("year"):
        bg = b[b["year"] == yr]
        out[str(int(yr))] = perf_summary(sg, bg, horizon=horizon)
    return out


def main():
    policy = json.loads((MODEL / "policy.json").read_text())
    path = MODEL / "model.txt"
    h = int(policy["horizon"])
    x, rows, names = load_data(h)
    if hashlib.sha256(path.read_bytes()).hexdigest() != policy["sha256"]["model.txt"] or policy["columns"] != names:
        raise ValueError("Frozen V4 model or columns changed")

    booster = lgb.Booster(model_file=str(path))
    parts = partition(rows["date"], rows["exit_date"])
    test_all = parts["test"]
    test_filled_mask = rows["filled"][test_all]
    test_filled = test_all[test_filled_mask]
    test_liq_filled = rows["is_liquid"][test_filled]

    sc_all = booster.predict(x_for(x, rows, test_all), num_threads=4)
    sc_filled = sc_all[test_filled_mask]
    rng = np.random.default_rng(7)
    rand_sc = rng.random(len(test_filled))

    trows = subset(rows, test_all)
    top, keep = int(policy["top"]), int(policy["keep"])

    # Main frozen backtest (15 bps/side default)
    avg_main, ph0_main = phase_avg_backtest(trows, sc_all, top=top, keep=keep, horizon=h, side_cost=DEFAULT_SIDE_COST)
    st0, bn0 = backtest_hysteresis(trows, sc_all, top=top, keep=keep, horizon=h, side_cost=DEFAULT_SIDE_COST, phase=0)

    # Hysteresis ablation: no buffer (keep = top)
    avg_nobuf, ph0_nobuf = phase_avg_backtest(trows, sc_all, top=top, keep=top, horizon=h, side_cost=DEFAULT_SIDE_COST)

    # Cost sensitivity: exact BIST tick+5bps, 10 bps/side, 15 bps/side, 25 bps/side
    cost_sens = {}
    for label, sc_val, tick_flag in (
        ("bist_tick_plus_5bps", DEFAULT_SIDE_COST, True),
        ("10bps_per_side", 0.0010, False),
        ("15bps_per_side", 0.0015, False),
        ("25bps_per_side", 0.0025, False),
    ):
        avg_c, _ = phase_avg_backtest(trows, sc_all, top=top, keep=keep, horizon=h,
                                      side_cost=sc_val, use_tick_cost=tick_flag)
        cost_sens[label] = avg_c

    # Baselines on test
    base_rank_all, base_rank_liq, base_bt = {}, {}, {}
    for bname in BASELINES:
        bsc_all = baseline_score(bname, x, rows, test_all, names)
        bsc_f = bsc_all[test_filled_mask]
        base_rank_all[bname] = rank_metrics(bsc_f, rows["excess"][test_filled], rows["t"][test_filled])
        base_rank_liq[bname] = rank_metrics(bsc_f[test_liq_filled], rows["excess_liq"][test_filled][test_liq_filled],
                                            rows["t"][test_filled][test_liq_filled])
        avg_b, _ = phase_avg_backtest(trows, bsc_all, top=top, keep=keep, horizon=h, side_cost=DEFAULT_SIDE_COST)
        base_bt[bname] = avg_b

    gain = booster.feature_importance("gain")
    importance = [dict(feature=names[i], gain_share=float(gain[i] / gain.sum())) for i in np.argsort(-gain)[:15]]

    start_d = str(pd.Timestamp(rows["date"][test_all].min()).date())
    end_d = str(pd.Timestamp(rows["exit_date"][test_all].max()).date())
    macro = macro_benchmarks(start_d, end_d)
    usd_ret = macro.get("usdtry", {}).get("total_return")
    usd_adjusted = None
    if usd_ret is not None:
        usd_adjusted = dict(
            strategy_net_usd=float((1.0 + avg_main["total_net"]) / (1.0 + usd_ret) - 1.0),
            benchmark_net_usd=float((1.0 + avg_main["bench_total_net"]) / (1.0 + usd_ret) - 1.0),
            xu100_usd=float((1.0 + macro["xu100"]["total_return"]) / (1.0 + usd_ret) - 1.0) if "xu100" in macro else None,
        )

    out = dict(
        policy=dict(model=policy["model"], horizon=h, top=top, keep=keep, trade=policy["trade"]),
        ranking=dict(
            model_all=rank_metrics(sc_filled, rows["excess"][test_filled], rows["t"][test_filled]),
            model_liquid=rank_metrics(sc_filled[test_liq_filled], rows["excess_liq"][test_filled][test_liq_filled],
                                      rows["t"][test_filled][test_liq_filled]),
            random_all=rank_metrics(rand_sc, rows["excess"][test_filled], rows["t"][test_filled]),
            baselines_all=base_rank_all,
            baselines_liquid=base_rank_liq,
        ),
        backtest=dict(
            phase_avg=avg_main,
            phase0=ph0_main,
            no_buffer_phase_avg=avg_nobuf,
            no_buffer_phase0=ph0_nobuf,
            cost_sensitivity=cost_sens,
            yearly_phase0=yearly_breakdown(st0, bn0, horizon=h),
            baselines=base_bt,
            macro=macro,
            usd_adjusted=usd_adjusted,
        ),
        importance=importance,
    )
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "test.json").write_text(json.dumps(out, indent=2, default=float))
    print("TEST RANK all_ic=", round(out["ranking"]["model_all"]["ic"], 4),
          "liq_ic=", round(out["ranking"]["model_liquid"]["ic"], 4),
          "liq_tmb=", round(out["ranking"]["model_liquid"]["top_minus_bottom_bps"], 2), "bp", flush=True)
    print("TEST BT (15bp/side, phase_avg): net=", round(avg_main["total_net"] * 100, 2),
          "% vs bench=", round(avg_main["bench_total_net"] * 100, 2),
          "% active=", round(avg_main["active_mean_bps"], 2),
          "bp/wk sharpe=", round(avg_main["sharpe"], 2),
          "IR=", round(avg_main["info_ratio"], 2),
          "turn=", round(avg_main["mean_turnover"], 2), flush=True)
    print("TEST BT (no buffer): net=", round(avg_nobuf["total_net"] * 100, 2),
          "% turn=", round(avg_nobuf["mean_turnover"], 2), flush=True)


if __name__ == "__main__":
    main()
