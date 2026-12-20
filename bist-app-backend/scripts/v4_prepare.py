"""Build the V4 daily cross-sectional dataset (2000 - 2026) for weekly (H=5) and bi-weekly (H=10).

Input : data/v2/prices.csv.gz, data/v2/calendar.csv
Output: data/v4/{x.npy, rows_h5.npz, rows_h10.npz, columns.json, codes.json}, reports/v4/data.json
"""
import json

import numpy as np
import pandas as pd

from package.v4 import (ALT_HORIZON, CALENDAR, DATA, HORIZON, REPORT, SOURCE,
                        features, panel, partition, targets)


def pack_rows(y, s_idx, t_idx, dates, h):
    exit_dates = dates[t_idx + h + 1]
    return dict(
        s=s_idx.astype(np.int16),
        t=t_idx.astype(np.int32),
        date=dates[t_idx].astype("datetime64[D]").astype(np.int32),
        exit_date=exit_dates.astype("datetime64[D]").astype(np.int32),
        is_liquid=y["is_liquid"][s_idx, t_idx],
        filled=y["filled"][s_idx, t_idx],
        fwd=y["fwd"][s_idx, t_idx].astype(np.float32),
        excess=y["excess"][s_idx, t_idx].astype(np.float32),
        excess_liq=y["excess_liq"][s_idx, t_idx].astype(np.float32),
        tick_rt=y["tick_rt"][s_idx, t_idx].astype(np.float32),
    )


def main():
    prices = pd.read_csv(SOURCE, parse_dates=["date"])
    cal = pd.read_csv(CALENDAR, parse_dates=["date"]).date
    codes, days, g = panel(prices, cal)
    del prices
    print(f"panel: {len(codes)} symbols x {len(days)} sessions ({days[0].date()} -> {days[-1].date()})", flush=True)
    names, f = features(g)
    turn20 = f["log_turnover_20"]
    y5 = targets(g, turn20, h=HORIZON)
    y10 = targets(g, turn20, h=ALT_HORIZON)

    # Master feature matrix on the union of H=5 and H=10 eligible rows.
    union = y5["eligible"] | y10["eligible"]
    su, tu = np.nonzero(union)
    x = np.column_stack([f[k][su, tu] for k in names]).astype(np.float32)
    del f
    if np.isinf(x).any():
        raise ValueError("Infinite values in V4 feature matrix")

    dates_arr = days.values.astype("datetime64[D]")
    T = len(days)
    key_u = su.astype(np.int64) * T + tu.astype(np.int64)

    def build_packed(y, h):
        si, ti = np.nonzero(y["eligible"])
        key = si.astype(np.int64) * T + ti.astype(np.int64)
        idx = np.searchsorted(key_u, key).astype(np.int32)
        if not np.array_equal(key_u[idx], key):
            raise ValueError(f"H={h} row index mismatch")
        r = pack_rows(y, si, ti, dates_arr, h)
        r["x_idx"] = idx
        return r

    rows5 = build_packed(y5, HORIZON)
    rows10 = build_packed(y10, ALT_HORIZON)

    DATA.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    np.save(DATA / "x.npy", x)
    np.savez(DATA / "rows_h5.npz", **rows5)
    np.savez(DATA / "rows_h10.npz", **rows10)
    (DATA / "columns.json").write_text(json.dumps(names, indent=2))
    (DATA / "codes.json").write_text(json.dumps(codes))

    def part_info(rows):
        d = rows["date"].astype("datetime64[D]")
        e = rows["exit_date"].astype("datetime64[D]")
        parts = partition(d, e)
        return {
            k: dict(
                rows=int(len(v)),
                filled=int(rows["filled"][v].sum()),
                liquid_filled=int((rows["filled"][v] & rows["is_liquid"][v]).sum()),
                sessions=int(len(np.unique(d[v]))) if len(v) else 0,
                first=str(d[v].min()) if len(v) else None,
                last=str(d[v].max()) if len(v) else None,
                last_exit=str(e[v].max()) if len(v) else None,
            )
            for k, v in parts.items()
        }

    info = dict(
        source=str(SOURCE.relative_to(SOURCE.parents[2])),
        symbols=len(codes),
        sessions=len(days),
        first=str(days[0].date()),
        last=str(days[-1].date()),
        features=len(names),
        h5=dict(eligible=int(len(rows5["t"])), filled=int(rows5["filled"].sum()), partitions=part_info(rows5)),
        h10=dict(eligible=int(len(rows10["t"])), filled=int(rows10["filled"].sum()), partitions=part_info(rows10)),
    )
    (REPORT / "data.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
