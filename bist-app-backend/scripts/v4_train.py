"""Train V4 weekly (H=5) and bi-weekly (H=10) cross-sectional rankers on 2000-2022 data.

Model, horizon, portfolio size, and hysteresis (no-trade buffer) are selected strictly on
validation (2023-2024), averaged across all rebalance weekday phases, then frozen with SHA-256.
Never reads 2025-2026 test targets.
"""
import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from package.v3 import group_rank
from package.v4 import (DATA, DEFAULT_SIDE_COST, MODEL, REPORT, TRADING_ENABLED,
                        backtest_hysteresis, partition, perf_summary)

COMMON = dict(
    learning_rate=.03, n_estimators=1500, min_child_samples=400, subsample=.7, subsample_freq=1,
    colsample_bytree=.6, reg_lambda=20., reg_alpha=1., n_jobs=4, random_state=420,
    deterministic=True, force_col_wise=True, verbosity=-1,
)

CANDIDATES = {
    "h5_huber_decay": dict(horizon=5, objective="huber", alpha=.04, num_leaves=31, universe="all", decay_years=4.0),
    "h5_huber_unif": dict(horizon=5, objective="huber", alpha=.04, num_leaves=31, universe="all", decay_years=None),
    "h5_huber_liq": dict(horizon=5, objective="huber", alpha=.04, num_leaves=15, universe="liquid", decay_years=4.0),
    "h5_binary_decay": dict(horizon=5, objective="binary", num_leaves=15, universe="all", decay_years=4.0),
    "h10_huber_decay": dict(horizon=10, objective="huber", alpha=.06, num_leaves=31, universe="all", decay_years=4.0),
    "h10_huber_liq": dict(horizon=10, objective="huber", alpha=.06, num_leaves=15, universe="liquid", decay_years=4.0),
}

BASELINES = {
    "reversal_5d": ("ex_ret_5d", -1.0),
    "momentum_60d": ("ex_ret_60d", 1.0),
    "momentum_12_1": ("rank_mom_12_1", 1.0),
    "low_vol_60d": ("vol_60d", -1.0),
    "low_span_1d": ("span_1d", -1.0),
}

TOPS = (10, 15, 20)
KEEP_MULTS = (1, 2, 3)


def load_data(horizon):
    x = np.load(DATA / "x.npy", mmap_mode="r")
    rows = dict(np.load(DATA / f"rows_h{horizon}.npz"))
    rows["date"] = rows["date"].astype("datetime64[D]")
    rows["exit_date"] = rows["exit_date"].astype("datetime64[D]")
    names = json.loads((DATA / "columns.json").read_text())
    return x, rows, names


def x_for(x, rows, idx):
    if "x_idx" in rows:
        return np.asarray(x[rows["x_idx"][idx]])
    return np.asarray(x[idx])


def baseline_score(name, x, rows, idx, names):
    col, sign = BASELINES[name]
    mat = x_for(x, rows, idx)
    return sign * np.nan_to_num(mat[:, names.index(col)].astype(float), nan=0.0)


def rank_metrics(score, excess, t):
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
    out = dict(
        rows=int(len(t)), days=int(df.t.nunique()), ic=float(ic.mean()),
        ic_positive_share=float((ic > 0).mean()), top_minus_bottom_bps=float(spread.mean() * 1e4),
        base_beat_rate=float(beat.mean()), accuracy=float(((a > .5) == beat).mean()),
    )
    for q in (.2, .1, .05):
        hi, lo = a >= 1 - q, a <= q
        sel = hi | lo
        out[f"accuracy_extreme_{int(q * 100)}pct"] = float(((hi & beat) | (lo & ~beat))[sel].mean())
        out[f"rows_extreme_{int(q * 100)}pct"] = int(sel.sum())
    return out


def subset(rows, idx):
    return {k: v[idx] for k, v in rows.items()}


def phase_avg_backtest(rows, score, top, keep, horizon, side_cost=DEFAULT_SIDE_COST, use_tick_cost=False):
    """Run all `horizon` weekday start phases and average summary metrics."""
    runs = []
    for ph in range(horizon):
        st, bn = backtest_hysteresis(rows, score, top=top, keep=keep, horizon=horizon,
                                     side_cost=side_cost, use_tick_cost=use_tick_cost, phase=ph)
        runs.append(perf_summary(st, bn, horizon=horizon))
    keys = [k for k in runs[0] if isinstance(runs[0][k], (int, float))]
    avg = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    avg["min_total_net"] = float(min(r["total_net"] for r in runs))
    avg["max_total_net"] = float(max(r["total_net"] for r in runs))
    avg["min_active_bps"] = float(min(r["active_mean_bps"] for r in runs))
    avg["max_active_bps"] = float(max(r["active_mean_bps"] for r in runs))
    return avg, runs[0]


def decay_weights(dates, half_life_years):
    if not half_life_years:
        return np.ones(len(dates), dtype=np.float32)
    age_days = (dates.max() - dates).astype("timedelta64[D]").astype(float)
    return (0.5 ** (age_days / (365.25 * half_life_years))).astype(np.float32)


def main():
    datasets = {h: load_data(h) for h in (5, 10)}
    trials = {}
    models = {}
    val_scores = {}

    for name, cfg in CANDIDATES.items():
        h = cfg["horizon"]
        x, rows, names = datasets[h]
        parts = partition(rows["date"], rows["exit_date"])
        target_col = "excess_liq" if cfg["universe"] == "liquid" else "excess"
        tr_mask = rows["filled"][parts["train"]] & np.isfinite(rows[target_col][parts["train"]])
        va_mask = rows["filled"][parts["valid"]]
        if cfg["universe"] == "liquid":
            tr_mask = tr_mask & rows["is_liquid"][parts["train"]]
            va_fit_mask = va_mask & rows["is_liquid"][parts["valid"]] & np.isfinite(rows[target_col][parts["valid"]])
        else:
            va_fit_mask = va_mask & np.isfinite(rows[target_col][parts["valid"]])
        tr_idx = parts["train"][tr_mask]
        va_fit_idx = parts["valid"][va_fit_mask]
        va_all_idx = parts["valid"]
        va_filled_idx = parts["valid"][va_mask]
        va_liq_filled = rows["is_liquid"][va_filled_idx] & np.isfinite(rows["excess_liq"][va_filled_idx])

        xt, xv_fit = x_for(x, rows, tr_idx), x_for(x, rows, va_fit_idx)
        ex_tr = rows[target_col][tr_idx]
        ex_va = rows[target_col][va_fit_idx]
        sw = decay_weights(rows["date"][tr_idx], cfg["decay_years"])

        if cfg["objective"] == "binary":
            yt, yv = (ex_tr > 0).astype(int), (ex_va > 0).astype(int)
            est = lgb.LGBMClassifier(objective="binary", num_leaves=cfg["num_leaves"], **COMMON)
        else:
            lo, hi = np.quantile(ex_tr, [.01, .99])
            yt, yv = ex_tr.clip(lo, hi), ex_va.clip(lo, hi)
            est = lgb.LGBMRegressor(objective="huber", alpha=cfg["alpha"], num_leaves=cfg["num_leaves"], **COMMON)

        est.fit(xt, yt, sample_weight=sw, eval_set=[(xv_fit, yv)],
                callbacks=[lgb.early_stopping(80, verbose=False)])
        booster = est.booster_
        sc_all_valid = booster.predict(x_for(x, rows, va_all_idx), num_threads=4)
        sc_filled = sc_all_valid[va_mask]

        m_all = rank_metrics(sc_filled, rows["excess"][va_filled_idx], rows["t"][va_filled_idx])
        m_liq = rank_metrics(sc_filled[va_liq_filled], rows["excess_liq"][va_filled_idx][va_liq_filled],
                             rows["t"][va_filled_idx][va_liq_filled])
        vrows = subset(rows, va_all_idx)
        pol_grid = {}
        for top in TOPS:
            for mult in KEEP_MULTS:
                keep = top * mult
                avg, ph0 = phase_avg_backtest(vrows, sc_all_valid, top=top, keep=keep, horizon=h)
                pol_grid[f"top{top}_keep{keep}"] = dict(top=top, keep=keep, phase_avg=avg, phase0=ph0)
        best_pol_key = max(pol_grid, key=lambda k: pol_grid[k]["phase_avg"]["active_mean_bps"])
        trials[name] = dict(
            config=cfg,
            best_iteration=int(est.best_iteration_ or COMMON["n_estimators"]),
            train_rows=int(len(tr_idx)),
            validation_all=m_all,
            validation_liquid=m_liq,
            best_policy=best_pol_key,
            policies=pol_grid,
        )
        models[name] = booster
        val_scores[name] = sc_all_valid
        bp = pol_grid[best_pol_key]["phase_avg"]
        print(f"{name:16s} iter={trials[name]['best_iteration']:3d} "
              f"all_ic={m_all['ic']:+.4f} liq_ic={m_liq['ic']:+.4f} "
              f"best={best_pol_key:12s} active={bp['active_mean_bps']:+6.2f}bp "
              f"net_tot={bp['total_net']*100:+6.1f}% vs_bench={bp['bench_total_net']*100:+6.1f}% "
              f"turn={bp['mean_turnover']:.2f}", flush=True)

    # Validation baselines on H=5 and H=10
    baselines = {}
    for h in (5, 10):
        x, rows, names = datasets[h]
        parts = partition(rows["date"], rows["exit_date"])
        va_all_idx = parts["valid"]
        va_filled_idx = va_all_idx[rows["filled"][va_all_idx]]
        va_liq_filled = rows["is_liquid"][va_filled_idx]
        vrows = subset(rows, va_all_idx)
        baselines[f"h{h}"] = {}
        for bname in BASELINES:
            sc_all = baseline_score(bname, x, rows, va_all_idx, names)
            sc_f = sc_all[rows["filled"][va_all_idx]]
            avg, ph0 = phase_avg_backtest(vrows, sc_all, top=15, keep=30, horizon=h)
            baselines[f"h{h}"][bname] = dict(
                validation_all=rank_metrics(sc_f, rows["excess"][va_filled_idx], rows["t"][va_filled_idx]),
                validation_liquid=rank_metrics(sc_f[va_liq_filled], rows["excess_liq"][va_filled_idx][va_liq_filled],
                                               rows["t"][va_filled_idx][va_liq_filled]),
                backtest_top15_keep30=avg,
            )

    # Select winning (candidate, top, keep) strictly by validation phase-avg active_mean_bps
    chosen_name = max(trials, key=lambda n: trials[n]["policies"][trials[n]["best_policy"]]["phase_avg"]["active_mean_bps"])
    best_pol_key = trials[chosen_name]["best_policy"]
    best_pol = trials[chosen_name]["policies"][best_pol_key]
    best_avg = best_pol["phase_avg"]
    # Keep the historical validation diagnostic separate from permission to trade.
    relative_edge = bool(best_avg["active_mean_bps"] > 0 and trials[chosen_name]["validation_liquid"]["ic"] > 0)

    MODEL.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    path = MODEL / "model.txt"
    models[chosen_name].save_model(str(path))
    _, _, names = datasets[CANDIDATES[chosen_name]["horizon"]]
    policy = dict(
        model=chosen_name,
        horizon=CANDIDATES[chosen_name]["horizon"],
        top=best_pol["top"],
        keep=best_pol["keep"],
        side_cost_bps=DEFAULT_SIDE_COST * 1e4,
        trade=TRADING_ENABLED,
        validation_relative_edge=relative_edge,
        columns=names,
        sha256={
            "model.txt": hashlib.sha256(path.read_bytes()).hexdigest(),
            "columns": hashlib.sha256(json.dumps(names).encode()).hexdigest(),
        },
        note="Frozen on 2023-2024 validation before scoring 2025-2026 test. Never re-select on test.",
    )
    (MODEL / "policy.json").write_text(json.dumps(policy, indent=2))
    (REPORT / "validation.json").write_text(json.dumps(dict(
        chosen=chosen_name, horizon=policy["horizon"], top=policy["top"], keep=policy["keep"],
        trade=TRADING_ENABLED, validation_relative_edge=relative_edge, trials=trials, baselines=baselines,
    ), indent=2))
    print(f"FROZEN {chosen_name} (H={policy['horizon']}) top={policy['top']} keep={policy['keep']} trade={policy['trade']}", flush=True)


if __name__ == "__main__":
    main()
