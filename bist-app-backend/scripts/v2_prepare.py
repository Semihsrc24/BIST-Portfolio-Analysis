"""Audit the raw exchange panel, then create a feature matrix without filling missing labels."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from package.quality import clean_prices
from package.v2 import DATA, SEQ, COLUMNS, HORIZON, outcomes, check_labels, signals, inputs_ok
from package.symbols import DELISTED, CHANGES


def cleaned(raw):
    clean, counts = clean_prices(raw)
    # Check for conflicting units / implausible unadjusted corporate actions.
    # No winsorization of ordinary trading days or of the targets.
    jumps = clean.groupby("symbol").close.pct_change(fill_method=None).abs() > .40
    wide = (clean.high / clean.low > 1.6) | (clean.date.dt.dayofweek > 4)
    counts["extreme_or_weekend"] = int((jumps | wide).sum())
    outside = jumps | wide
    result = clean.loc[~outside].copy()
    counts["clean_rows"] = len(result)
    return result, counts


def main():
    spec = json.loads((DATA / "download.json").read_text())
    expected = set(spec["active"]) | set(spec["retired"]) | {"XU100"}
    if expected - spec["results"].keys():
        raise RuntimeError("Unfinished download")
    ok = [s for s, result in spec["results"].items() if result == "ok" and s != "XU100"]
    if len(ok) < 400:
        raise RuntimeError("Check provider coverage")
    counts = Counter()
    coverage, rows = {}, []
    for symbol in ok:
        path = DATA / "quotes" / (symbol + ".csv.gz")
        raw = pd.read_csv(path, parse_dates=["date"])
        if set(raw.symbol) != {symbol + ".IS"} or not (raw.date < spec["end"]).all():
            raise ValueError(f"Invalid identity or dates {symbol}")
        df, stats = cleaned(raw)
        counts.update(stats)
        if not df.empty:
            coverage[symbol] = dict(start=str(df.date.min().date()), end=str(df.date.max().date()),
                                    rows=len(df), retired=symbol in DELISTED)
            rows.append(df)
    panel = pd.concat(rows, ignore_index=True)
    del rows
    if panel.duplicated(["symbol", "date"]).any():
        raise ValueError("Duplicate identity after normalization")
    # Missing XU100 quotes on international holidays should not silently stretch the horizon.
    traded = panel.groupby("date").symbol.nunique()
    cal = traded[traded >= 10].index.sort_values()
    benchmark = pd.read_csv(DATA / "quotes/XU100.csv.gz", parse_dates=["date"])
    index_days = pd.DatetimeIndex(benchmark.date.unique())
    counts["non_session_rows"] = int((~panel.date.isin(cal)).sum())
    panel = panel[panel.date.isin(cal)].copy()
    counts["clean_rows"] = len(panel)
    panel.to_csv(DATA / "prices.csv.gz", index=False, compression={"method":"gzip", "compresslevel":2})
    benchmark[["date","close"]].rename(columns={"close":"Close"}).to_csv(DATA / "bist.csv", index=False)
    pd.Series(cal, name="date").to_csv(DATA / "calendar.csv",index=False)
    stale = sorted(s for s, meta in coverage.items() if not meta["retired"] and meta["end"] != str(cal.max().date()))
    missing = {s:k for s,k in spec["results"].items() if k != "ok"}
    info = dict(start=str(cal.min().date()), end=str(cal.max().date()), sessions=len(cal),
                extra_sessions_vs_index=len(cal.difference(index_days)), requested=len(spec["results"])-1,
                stocks=panel.symbol.nunique(), stale=stale, active_today=int(traded.iloc[-1]),
                retired_attempted=len(spec["retired"]), retired_downloaded=len(set(ok)&set(spec["retired"])),
                retired_with_history=sorted(set(coverage)&set(spec["retired"])),
                unresolved=missing, official_delisted=len(DELISTED), changes=len(CHANGES))
    print("Coverage", info["stocks"], info["end"], counts, flush=True)
    pd.DataFrame.from_dict(coverage, orient="index").rename_axis("symbol").to_csv(DATA / "coverage.csv")
    news = pd.concat([pd.read_csv(DATA / f) for f in ("tone.csv.gz", "rss.csv.gz") if (DATA / f).exists()], ignore_index=True)
    news.published_at = pd.to_datetime(news.published_at, utc=True, format="mixed")
    feeds = dict(list(news.groupby("symbol")))
    X, Y, sequence, codes, positions, dates, targets, next_return, closes = ([] for _ in range(9))
    offset = 0
    n_symbols = 0
    for symbol, part in panel.groupby("symbol"):
        days = cal[cal >= part.date.min()]
        bars = part.set_index("date").reindex(days)
        x = signals(bars, feeds.get(symbol.removesuffix(".IS")))
        y, _ = outcomes(bars.close)
        visible = bars.close.notna()
        counts["unavailable_targets"] += int((visible & y.isna()).sum())
        counts["no_future_close"] += int(visible.iloc[-HORIZON:].sum())
        usable = inputs_ok(x)
        counts["warmup_or_feature_gap"] += int((~usable & y.notna()).sum())
        idx = np.flatnonzero(usable & y.notna())
        if not len(idx):
            continue
        n_symbols += 1
        yy = y.iloc[idx].to_numpy(np.int8)
        check_labels(bars.close, idx, yy)
        X.append(x.iloc[idx][COLUMNS].to_numpy(np.float32))
        Y.append(yy)
        next_return.append((bars.close.shift(-1) / bars.close - 1).iloc[idx].to_numpy(np.float32))
        closes.append(bars.close.iloc[idx].to_numpy(np.float32))
        dates.append(days.values[idx].astype("datetime64[D]").astype(np.int32))
        targets.append(days.values[idx + HORIZON].astype("datetime64[D]").astype(np.int32))
        positions.append(idx.astype(np.int32) + offset)
        sequence.append(x[SEQ].to_numpy(np.float32))
        offset += len(x)
        codes.append(np.full(len(idx), symbol, dtype="U10"))
        if n_symbols % 100 == 0:
            print("feature symbols", n_symbols, flush=True)
    arrays = dict(x=X, y=Y, seq=sequence, code=codes, idx=positions, date=dates, target_date=targets,
                  next_return=next_return, close=closes)
    out = DATA / "matrix"
    out.mkdir(exist_ok=True)
    for name in list(arrays):
        v = np.concatenate(arrays.pop(name))
        np.save(out / (name+".npy"), v, allow_pickle=False)
        if name == "y":
            counts["validated_labels"] = len(v)
            counts["incorrect_labels"] = 0
        del v
    if counts["validated_labels"] + counts["warmup_or_feature_gap"] + counts["unavailable_targets"] != len(panel):
        raise RuntimeError("Unaccounted observations")
    info.update(audit=counts, training_universe=n_symbols, columns=COLUMNS)
    Path("reports/v2_data.json").write_text(json.dumps(info, indent=2))
    print(counts, flush=True)


if __name__ == "__main__":
    main()
