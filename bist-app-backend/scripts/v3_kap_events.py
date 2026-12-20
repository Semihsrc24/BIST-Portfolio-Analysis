"""Event study: 30-minute and 60-minute market-relative returns after in-session KAP disclosures.

Causal rule: a disclosure published at local Istanbul time `pub` falls in 5-minute bar
t = floor(pub, 5min) which closes at t + 5min > pub. Earliest actionable entry is bar t+1 open
(strictly after publication). Exit is bar t+h close (h=6 for ~30 min, h=12 for ~60 min), same
session only. Market return at each bar is the equal-weight mean of all filled BIST stocks.
"""
import json

import numpy as np
import pandas as pd

from package.intraday import N
from package.v2 import DATA as DAILY
from package.v3 import DATA, REPORT, SOURCE, grid, side_cost, targets, partition
from .v3_prepare import sessions


def bucket_stats(df, mask):
    sub = df[mask]
    if not len(sub):
        return dict(events=0)
    return dict(
        events=int(len(sub)),
        symbols=int(sub.code.nunique()),
        mean_fwd_bps=float(sub.fwd.mean() * 1e4),
        mean_excess_bps=float(sub.excess.mean() * 1e4),
        median_excess_bps=float(sub.excess.median() * 1e4),
        beat_market_rate=float((sub.excess > 0).mean()),
        mean_net_bps=float((sub.fwd - sub.cost).mean() * 1e4),
        net_positive_rate=float(((sub.fwd - sub.cost) > 0).mean()),
        mean_cost_bps=float(sub.cost.mean() * 1e4),
    )


def horizon_table(events, g, stamps, code_to_i, h):
    y = targets(g, h=h)
    stamp_to_t = {ts: i for i, ts in enumerate(stamps)}
    recs = []
    for row in events.itertuples(index=False):
        s = code_to_i.get(row.code)
        if s is None:
            continue
        bar_ts = row.time.floor("5min")
        t = stamp_to_t.get(bar_ts)
        if t is None or not y["filled"][s, t]:
            continue
        # Verify strictly causal entry: bar t+1 starts at bar_ts + 5min > row.time.
        if bar_ts + pd.Timedelta(minutes=5) <= row.time:
            raise ValueError("Non-causal KAP alignment")
        recs.append(dict(code=row.code, date=bar_ts.normalize(), time=row.time, tone=float(row.tone),
                         fwd=float(y["fwd"][s, t]), excess=float(y["excess"][s, t]),
                         cost=float(y["cost"][s, t])))
    return pd.DataFrame(recs)


def main():
    frames = {p.name.removesuffix(".csv.gz"): pd.read_csv(p) for p in sorted(SOURCE.glob("*.csv.gz"))}
    days = sessions(frames)
    codes, stamps, g, _ = grid(frames, days)
    del frames
    code_to_i = {c: i for i, c in enumerate(codes)}

    raw = pd.read_csv(DAILY / "kap/events.csv.gz")
    raw["code"] = raw.symbol.str.removesuffix(".IS")
    raw["time"] = pd.to_datetime(raw.published, format="mixed")
    # Average multiple disclosures for the same symbol within the same 5-minute bar.
    raw["bar"] = raw.time.dt.floor("5min")
    events = raw.groupby(["code", "bar"], as_index=False).agg(time=("time", "max"), tone=("tone", "mean"))

    out = dict(source_events=int(len(raw)), grouped_events=int(len(events)), horizons={})
    for label, h in (("30m", 6), ("60m", 12)):
        df = horizon_table(events, g, stamps, code_to_i, h)
        dates = df.date.to_numpy(dtype="datetime64[D]") if len(df) else np.array([], "datetime64[D]")
        parts = partition(dates)
        # Positive vs negative tone threshold fixed a priori at +-0.25 (zero tuning on test).
        summary = dict(
            all=bucket_stats(df, np.ones(len(df), bool)),
            positive_tone=bucket_stats(df, df.tone >= .25),
            neutral_tone=bucket_stats(df, (df.tone > -.25) & (df.tone < .25)),
            negative_tone=bucket_stats(df, df.tone <= -.25),
            tone_excess_corr=float(df.tone.corr(df.excess)) if len(df) > 2 else None,
            by_period={},
        )
        for p, idx in parts.items():
            sub = df.iloc[idx]
            summary["by_period"][p] = dict(
                all=bucket_stats(sub, np.ones(len(sub), bool)),
                positive_tone=bucket_stats(sub, sub.tone >= .25),
                negative_tone=bucket_stats(sub, sub.tone <= -.25),
            )
        out["horizons"][label] = summary
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "kap_events.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
