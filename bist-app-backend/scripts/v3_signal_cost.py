"""Do the old 5-minute model's strongest BUY signals survive trading costs?

Uses the frozen test outputs of scripts.intraday_train (23 Nov - 15 Dec 2026).
Realistic fill: buy at the next bar's open, sell at its close (the old target bar).
Optimistic fill: buy at the signal bar's close (not achievable after seeing the bar).
Cost per side: package.v3.side_cost (5 bps commission + half a price step).
"""
import json

import numpy as np

from package.intraday import DATA
from package.v3 import REPORT, side_cost

SEQ = dict(ret=0, gap=1, body=2, price=6)   # column order of package.intraday.STEPS


def main():
    out = np.load(DATA / "minute_outputs.npz")
    rows = out["rows"]
    p = out["probas"][:, 0] * .375 + out["probas"][:, 1] * .375 + out["probas"][:, 2] * .25
    seq = np.load(DATA / "matrix/seq.npy", mmap_mode="r")
    idx = np.load(DATA / "matrix/minute_idx.npy")[rows].astype(np.int64)
    y = np.load(DATA / "matrix/minute_y.npy")[rows]
    now, nxt = np.asarray(seq[idx]), np.asarray(seq[idx + 1])
    close_t, close_n = now[:, SEQ["price"]], nxt[:, SEQ["price"]]
    open_n = close_t * (1 + nxt[:, SEQ["gap"]])
    realistic = close_n / open_n - 1 - side_cost(open_n) - side_cost(close_n)
    optimistic = close_n / close_t - 1 - side_cost(close_t) - side_cost(close_n)
    gross = close_n / open_n - 1
    report = {}
    for q in (10, 1, .1):
        m = p[:, 2] >= np.percentile(p[:, 2], 100 - q)
        report[f"buy_top_{q}pct"] = dict(
            signals=int(m.sum()), direction_hit=float((y[m] == 2).mean()),
            gross_next_open_to_close_bps=float(np.nanmean(gross[m]) * 1e4),
            net_realistic_bps=float(np.nanmean(realistic[m]) * 1e4),
            net_realistic_positive_share=float(np.nanmean(realistic[m] > 0)),
            net_optimistic_bps=float(np.nanmean(optimistic[m]) * 1e4),
            mean_round_trip_cost_bps=float(np.nanmean(side_cost(open_n[m]) + side_cost(close_n[m])) * 1e4),
            median_price=float(np.median(close_t[m])))
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "old_signal_costs.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
