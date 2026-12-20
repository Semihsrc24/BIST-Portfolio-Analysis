"""Train V3 rankers. Model, trading policy, and confidence thresholds are selected on
validation only, then frozen with SHA-256 hashes.

Run after scripts.v3_prepare. Never reads test or forward targets.
"""
import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from package.v3 import (DATA, MODEL, REPORT, REBALANCE, backtest, group_rank,
                        liquid_mask, partition, side_cost, summary)

CANDIDATES = {
    "binary_15": dict(objective="binary", target="excess_pos", num_leaves=15),
    "binary_63": dict(objective="binary", target="excess_pos", num_leaves=63),
    "huber_31": dict(objective="huber", target="excess_clip", alpha=.01, num_leaves=31),
    "cost_aware_31": dict(objective="binary", target="excess_gt_cost", num_leaves=31),
}
COMMON = dict(learning_rate=.05, n_estimators=1500, min_child_samples=1000, subsample=.7, subsample_freq=1,
              colsample_bytree=.7, reg_lambda=10., n_jobs=4, random_state=318, deterministic=True,
              force_col_wise=True, verbosity=-1)
TOPS = (5, 10, 20, 40)
GATE_PCTLS = (90, 95)
BASELINES = {"momentum_60m": ("ex_ret_12", 1.), "reversal_60m": ("ex_ret_12", -1.),
             "reversal_15m": ("ex_ret_3", -1.)}


def load():
    x = np.load(DATA / "x.npy", mmap_mode="r")
    rows = dict(np.load(DATA / "rows.npz"))
    rows["date"] = rows["date"].astype("datetime64[D]")
    names = json.loads((DATA / "columns.json").read_text())
    return x, rows, names


def rank_metrics(score, excess, t):
    """Per-bar ranking quality. Uses only rows with a filled 60-minute trade."""
    a, b = group_rank(score, t), group_rank(excess, t)
    df = pd.DataFrame(dict(t=t, a=a, b=b, ab=a * b, aa=a * a, bb=b * b, ex=excess))
    g = df.groupby("t")
    m = g[["a", "b", "ab", "aa", "bb"]].mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = (m.ab - m.a * m.b) / np.sqrt((m.aa - m.a ** 2) * (m.bb - m.b ** 2))
    top = df[df.a >= .9].groupby("t").ex.mean()
    bottom = df[df.a <= .1].groupby("t").ex.mean()
    spread = (top - bottom).dropna()
    beat = excess > 0
    out = dict(rows=int(len(t)), bars=int(df.t.nunique()), ic=float(ic.mean()),
               ic_positive_share=float((ic > 0).mean()), top_minus_bottom_bps=float(spread.mean() * 1e4),
               base_beat_rate=float(beat.mean()), accuracy=float(((a > .5) == beat).mean()))
    for q in (.2, .1, .05, .01):
        hi, lo = a >= 1 - q, a <= q
        sel = hi | lo
        out[f"accuracy_extreme_{int(q * 100)}pct"] = float(((hi & beat) | (lo & ~beat))[sel].mean())
        out[f"rows_extreme_{int(q * 100)}pct"] = int(sel.sum())
    return out


def scores_for(model, x, idx, names):
    if model in BASELINES:
        col, sign = BASELINES[model]
        return sign * np.nan_to_num(np.asarray(x[idx, names.index(col)], float))
    return model.predict(np.asarray(x[idx]), num_threads=4)


def subset(rows, idx):
    return {k: v[idx] for k, v in rows.items()}


def trade_score(raw_score, prices, mode):
    if mode == "net_of_cost":
        return raw_score - 2. * side_cost(prices)
    return raw_score


def main():
    x, rows, names = load()
    parts = partition(rows["date"])
    train = parts["train"][rows["filled"][parts["train"]]]
    valid_all = parts["valid"]
    valid = valid_all[rows["filled"][valid_all]]
    xt, xv = np.asarray(x[train]), np.asarray(x[valid])
    ex, cost = rows["excess"], rows["cost"]
    v_liq_filled = liquid_mask(subset(rows, valid))
    print("train", len(train), "valid", len(valid), "valid_liquid", int(v_liq_filled.sum()), flush=True)

    trials = {}
    models = {}
    for name, cfg in CANDIDATES.items():
        params = {k: v for k, v in cfg.items() if k != "target"}
        target = cfg["target"]
        if target == "excess_pos":
            yt, yv = (ex[train] > 0).astype(int), (ex[valid] > 0).astype(int)
            est = lgb.LGBMClassifier(**params, **COMMON)
        elif target == "excess_gt_cost":
            yt, yv = (ex[train] > cost[train]).astype(int), (ex[valid] > cost[valid]).astype(int)
            est = lgb.LGBMClassifier(**params, **COMMON)
        else:
            lo, hi = np.quantile(ex[train], [.01, .99])
            yt, yv = ex[train].clip(lo, hi), ex[valid].clip(lo, hi)
            est = lgb.LGBMRegressor(**params, **COMMON)
        est.fit(xt, yt, eval_set=[(xv, yv)], callbacks=[lgb.early_stopping(100, verbose=False)])
        booster = est.booster_
        score = booster.predict(xv, num_threads=4)
        trials[name] = dict(
            params=cfg,
            best_iteration=int(est.best_iteration_ or COMMON["n_estimators"]),
            validation=rank_metrics(score, ex[valid], rows["t"][valid]),
            validation_liquid=rank_metrics(score[v_liq_filled], ex[valid][v_liq_filled],
                                           rows["t"][valid][v_liq_filled]),
        )
        models[name] = booster
        print(name, trials[name]["best_iteration"],
              "all_ic=", round(trials[name]["validation"]["ic"], 4),
              "liq_ic=", round(trials[name]["validation_liquid"]["ic"], 4),
              "all_tmb=", round(trials[name]["validation"]["top_minus_bottom_bps"], 2), flush=True)

    baselines = {k: rank_metrics(scores_for(k, x, valid, names), ex[valid], rows["t"][valid]) for k in BASELINES}
    baselines_liquid = {k: rank_metrics(scores_for(k, x, valid, names)[v_liq_filled],
                                        ex[valid][v_liq_filled], rows["t"][valid][v_liq_filled])
                        for k in BASELINES}
    chosen = max(trials, key=lambda k: trials[k]["validation"]["top_minus_bottom_bps"])
    booster = models[chosen]

    # Trading policy on validation: portfolio size and optional cost-adjusted ranking.
    vrows = subset(rows, valid_all)
    vraw = booster.predict(np.asarray(x[valid_all]), num_threads=4)
    modes = ("raw", "net_of_cost") if CANDIDATES[chosen]["target"] == "excess_clip" else ("raw",)
    policies = {}
    for mode in modes:
        vscore = trade_score(vraw, vrows["price"], mode)
        for top in TOPS:
            strat, bench = backtest(vrows, vscore, top)
            policies[f"{mode}_top{top}"] = dict(
                mode=mode, top=top,
                strategy=summary(strat.net), gross=summary(strat.gross),
                benchmark=summary(bench.net), benchmark_gross=summary(bench.gross),
                mean_cost_bps=float(strat.cost.mean() * 1e4),
            )
    best_key = max(policies, key=lambda k: policies[k]["strategy"]["mean_bps"])
    mode = policies[best_key]["mode"]
    top = policies[best_key]["top"]
    trade = policies[best_key]["strategy"]["mean_bps"] > 0

    # Freeze selective confidence thresholds from validation liquid rebalance universe.
    vscore = trade_score(vraw, vrows["price"], mode)
    rebal_liq = np.isin(vrows["slot"], REBALANCE) & liquid_mask(vrows)
    gates = {}
    gate_results = {}
    for pctl in GATE_PCTLS:
        thr = float(np.percentile(vscore[rebal_liq], pctl))
        gates[f"q{pctl}"] = thr
        strat, bench = backtest(vrows, vscore, top, threshold=thr)
        gate_results[f"q{pctl}"] = dict(
            threshold=thr, strategy=summary(strat.net), gross=summary(strat.gross),
            mean_cost_bps=float(strat.cost.mean() * 1e4) if len(strat) else None,
        )

    MODEL.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    path = MODEL / "model.txt"
    booster.save_model(str(path))
    policy = dict(
        model=chosen, mode=mode, top=top, trade=bool(trade), gates=gates, columns=names,
        sha256={"model.txt": hashlib.sha256(path.read_bytes()).hexdigest(),
                "x.npy_columns": hashlib.sha256(json.dumps(names).encode()).hexdigest()},
        note="Frozen before scoring test/forward. Do not re-select after looking at test.",
    )
    (MODEL / "policy.json").write_text(json.dumps(policy, indent=2))
    (REPORT / "validation.json").write_text(json.dumps(dict(
        chosen=chosen, mode=mode, top=top, trade=bool(trade), trials=trials,
        baselines=baselines, baselines_liquid=baselines_liquid,
        policies=policies, gated=gate_results,
    ), indent=2))
    print("Frozen", chosen, "mode", mode, "top", top, "trade", trade, flush=True)


if __name__ == "__main__":
    main()
