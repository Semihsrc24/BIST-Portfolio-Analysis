"""Write cleaned copies and a reproducible OHLCV audit. Never overwrite raw data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from package.quality import KEY, OHLCV, clean_prices
from package.symbols import EVENTS, active_codes


def audit(raw):
    clean, stats = clean_prices(raw)
    if clean.empty:
        raise ValueError("No valid rows for audit")
    groups = clean.groupby("symbol")
    changes = groups.close.pct_change(fill_method=None)
    sessions = pd.Index(sorted(clean.date.unique()))
    profile = groups.agg(first=("date", "min"), last=("date", "max"), rows=("date", "size"))
    profile["missing_sessions"] = (sessions.get_indexer(profile["last"]) -
                                   sessions.get_indexer(profile["first"]) + 1 - profile.rows)
    profile["first"] = profile["first"].dt.strftime("%Y-%m-%d")
    profile["last"] = profile["last"].dt.strftime("%Y-%m-%d")
    stats["symbols"] = profile.to_dict(orient="index")
    stats["inactive_or_renamed"] = sorted(set(clean.symbol.str.removesuffix(".IS")) -
                                          set(active_codes(profile.index)))
    stats["return_quantiles"] = changes.quantile([.01, .25, .5, .75, .99]).to_dict()
    flagged = clean.loc[changes.abs() > 0.2, KEY].copy()
    flagged["date"] = flagged.date.dt.strftime("%Y-%m-%d")
    flagged["return"] = changes.loc[flagged.index].round(6)
    stats["review_moves_over_20pct"] = flagged.to_dict(orient="records")
    return clean, stats


def run(paths, output):
    output.mkdir(parents=True, exist_ok=True)
    report = {"symbol_snapshot": EVENTS["retrieved"], "files": {}, "overlap": []}
    previous = {}
    for path in paths:
        clean, info = audit(pd.read_csv(path))
        report["files"][path.name] = info
        target = output / (path.stem + "_clean.csv")
        if target.resolve() in {source.resolve() for source in paths}:
            raise ValueError("Output would overwrite input")
        clean.to_csv(target, index=False)
        for name, other in previous.items():
            shared = clean.merge(other, on=KEY, validate="1:1")
            mismatch = {col: int((~np.isclose(shared[col + "_x"], shared[col + "_y"],
                                              rtol=1e-6, atol=1e-8)).sum()) for col in OHLCV}
            report["overlap"].append(dict(files=[name, path.name], common_keys=len(shared),
                                          differing_values=mismatch))
        previous[path.name] = clean
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", type=Path,
                        default=[Path("data/raw/bist_ohlcv_10y.csv"), Path("data/raw/bist_ohlcv_3y.csv")])
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--report", type=Path, default=Path("reports/data_quality.json"))
    args = parser.parse_args()
    report = run(args.files, args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, info in report["files"].items():
        print(name, info["input_rows"], "->", info["clean_rows"])
