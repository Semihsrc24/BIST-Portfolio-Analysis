"""Build the V3 dataset: causal features and 60-minute market-relative targets.

Input : data/intraday/forward/*.csv.gz (Yahoo 5-minute bars, 25 Sep - 17 Dec 2026)
Output: data/intraday/v3/{x.npy, rows.npz, columns.json, codes.json}, reports/v3/data.json
"""
import json

import numpy as np
import pandas as pd

from package.intraday import N
from package.v3 import DATA, REPORT, SOURCE, H, features, grid, targets, partition


def sessions(frames, minimum=10):
    seen = {}
    for d in frames.values():
        t = pd.to_datetime(d.time, utc=True).dt.tz_convert("Europe/Istanbul")
        inside = t[(t.dt.hour >= 10) & (t.dt.hour < 18)]
        for day in inside.dt.tz_localize(None).dt.normalize().unique():
            seen[day] = seen.get(day, 0) + 1
    return pd.DatetimeIndex(sorted(k for k, v in seen.items() if v >= minimum))


def main():
    frames = {p.name.removesuffix(".csv.gz"): pd.read_csv(p) for p in sorted(SOURCE.glob("*.csv.gz"))}
    days = sessions(frames)
    codes, stamps, g, audit = grid(frames, days)
    del frames
    print("grid", len(codes), len(days), flush=True)
    names, f = features(g)
    y = targets(g)
    s_idx, t_idx = np.nonzero(y["eligible"])
    x = np.column_stack([f[k][s_idx, t_idx] for k in names]).astype(np.float32)
    del f
    dates = stamps.values.astype("datetime64[D]")[t_idx]
    turnover = x[:, names.index("log_turnover5")]
    rows = dict(s=s_idx.astype(np.int16), t=t_idx.astype(np.int32), slot=(t_idx % N).astype(np.int8),
                date=dates.astype(np.int32), price=g["close"][s_idx, t_idx].astype(np.float32),
                turnover=turnover, filled=y["filled"][s_idx, t_idx],
                fwd=y["fwd"][s_idx, t_idx].astype(np.float32),
                excess=y["excess"][s_idx, t_idx].astype(np.float32),
                cost=y["cost"][s_idx, t_idx].astype(np.float32))
    if np.isinf(x).any() or not np.isfinite(rows["excess"][rows["filled"]]).all():
        raise ValueError("Bad V3 matrix")
    DATA.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    np.save(DATA / "x.npy", x)
    np.savez(DATA / "rows.npz", **rows)
    (DATA / "columns.json").write_text(json.dumps(names, indent=2))
    (DATA / "codes.json").write_text(json.dumps(codes))
    parts = partition(dates)
    info = dict(source=str(SOURCE.relative_to(SOURCE.parents[2])), symbols=len(codes), sessions=len(days),
                first=str(days[0].date()), last=str(days[-1].date()), horizon_bars=H, features=len(names),
                eligible=int(len(t_idx)), filled=int(rows["filled"].sum()), cleaning=audit,
                partitions={k: dict(rows=int(len(v)), filled=int(rows["filled"][v].sum()),
                                    sessions=int(len(np.unique(dates[v]))),
                                    first=str(dates[v].min()) if len(v) else None,
                                    last=str(dates[v].max()) if len(v) else None)
                            for k, v in parts.items()},
                mean_round_trip_cost_bps=float(np.nanmean(rows["cost"]) * 1e4),
                median_round_trip_cost_bps=float(np.nanmedian(rows["cost"]) * 1e4))
    (REPORT / "data.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
