"""Score the frozen V3 model on test (23 Nov - 15 Dec) and forward (16 - 17 Dec) sessions.

Verifies the model hash recorded by scripts.v3_train. Changes nothing that was selected.
"""
import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from package.v3 import MODEL, REPORT, backtest, liquid_mask, partition, summary
from .v3_train import BASELINES, load, rank_metrics, scores_for, subset, trade_score


def evaluate(part, idx, x, rows, names, booster, policy):
    filled = idx[rows["filled"][idx]]
    ex, t = rows["excess"], rows["t"]
    raw_score = booster.predict(np.asarray(x[idx]), num_threads=4)
    by_row = pd.Series(raw_score, index=idx)
    f_score = by_row[filled].to_numpy()
    f_liq = liquid_mask(subset(rows, filled))
    result = dict(
        model=rank_metrics(f_score, ex[filled], t[filled]),
        model_liquid=rank_metrics(f_score[f_liq], ex[filled][f_liq], t[filled][f_liq]),
        baselines={k: rank_metrics(scores_for(k, x, filled, names), ex[filled], t[filled]) for k in BASELINES},
        baselines_liquid={k: rank_metrics(scores_for(k, x, filled, names)[f_liq],
                                          ex[filled][f_liq], t[filled][f_liq]) for k in BASELINES},
        random=rank_metrics(np.random.default_rng(7).random(len(filled)), ex[filled], t[filled]),
    )
    r = subset(rows, idx)
    mode = policy.get("mode", "raw")
    t_score = trade_score(raw_score, r["price"], mode)
    strat, bench = backtest(r, t_score, policy["top"])
    strat_raw, _ = backtest(r, raw_score, policy["top"])
    days = pd.Series(r["date"]).groupby(r["t"]).first()
    daily = pd.DataFrame(dict(strategy=strat.net, benchmark=bench.net)).groupby(days).apply(
        lambda d: (1 + d).prod() - 1)
    bt = dict(
        mode=mode, top=policy["top"], policy_trade=policy["trade"],
        strategy=summary(strat.net), strategy_gross=summary(strat.gross),
        strategy_raw_rank=summary(strat_raw.net), strategy_raw_rank_gross=summary(strat_raw.gross),
        benchmark=summary(bench.net), benchmark_gross=summary(bench.gross),
        mean_cost_bps=float(strat.cost.mean() * 1e4),
        raw_rank_cost_bps=float(strat_raw.cost.mean() * 1e4),
        daily={str(k.date() if hasattr(k, "date") else k): v for k, v in daily.round(6).to_dict("index").items()},
    )
    bt["gated"] = {}
    for gname, thr in policy.get("gates", {}).items():
        gs, _ = backtest(r, t_score, policy["top"], threshold=thr)
        bt["gated"][gname] = dict(
            threshold=thr, strategy=summary(gs.net), gross=summary(gs.gross),
            mean_cost_bps=float(gs.cost.mean() * 1e4) if len(gs) else None,
        )
    for name in BASELINES:
        s, _ = backtest(r, scores_for(name, x, idx, names), policy["top"])
        bt[name] = summary(s.net)
    result["backtest"] = bt
    return result


def main():
    x, rows, names = load()
    policy = json.loads((MODEL / "policy.json").read_text())
    path = MODEL / "model.txt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != policy["sha256"]["model.txt"] or policy["columns"] != names:
        raise ValueError("Frozen V3 model or columns changed")
    booster = lgb.Booster(model_file=str(path))
    parts = partition(rows["date"])
    gain = booster.feature_importance("gain")
    importance = [dict(feature=names[i], gain_share=float(gain[i] / gain.sum())) for i in np.argsort(-gain)[:15]]
    out = {}
    for part in ("test", "forward"):
        out[part] = evaluate(part, parts[part], x, rows, names, booster, policy)
        print(part, "all_ic=", round(out[part]["model"]["ic"], 4),
              "liq_ic=", round(out[part]["model_liquid"]["ic"], 4),
              "net_bps=", round(out[part]["backtest"]["strategy"]["mean_bps"], 2),
              "gross_bps=", round(out[part]["backtest"]["strategy_gross"]["mean_bps"], 2), flush=True)
    out["importance"] = importance
    (REPORT / "test.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
