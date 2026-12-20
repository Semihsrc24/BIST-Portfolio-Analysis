"""Rebuild observed histories and label keys for the same four frozen panels."""
import json
import numpy as np
import pandas as pd

from package.features import training_frame
from package.sequence_data import DATA, COLUMNS, PRICE, observations, windows


def prepare():
    report = json.loads((DATA.parents[1] / "reports/expanded.json").read_text())
    cutoff = pd.Timestamp(report["cutoff"])
    base = pd.read_csv("data/raw/bist_ohlcv_10y.csv")
    extra = pd.read_csv(DATA / "additional.csv")
    extra = extra[extra.symbol.isin(report["added_symbols"]) & (extra.date <= report["cutoff"])]
    for name in ("train", "recent", "unseen_symbols", "control"):
        if name == "train":
            raw = pd.concat([base, extra], ignore_index=True)
            labels = pd.concat([training_frame(base), training_frame(extra)], ignore_index=True)
            labels = labels.sort_values(["date", "symbol"])
            if labels.target_date.max() > cutoff or len(labels) != report["rows"]:
                raise ValueError("Training window changed")
        else:
            raw = pd.read_csv(DATA / (name + ".csv"))
            frame = training_frame(raw)
            labels = frame[frame.date > cutoff]
            if name != "recent" and set(labels.symbol).intersection(set(base.symbol) | set(extra.symbol)):
                raise ValueError("Held-out stocks included in training")
        hist = observations(raw)
        idx = windows(hist, labels)
        x = hist[COLUMNS].to_numpy(np.float32)
        if not np.allclose(x[idx[:, -1], :len(PRICE)], labels[PRICE].to_numpy(), equal_nan=True):
            raise ValueError("Mismatch between target-day features and observable history")
        labels.to_csv(DATA / f"seq_{name}.csv.gz", index=False)
        np.savez(DATA / f"seq_{name}.npz", x=x, idx=idx.astype(np.int32), columns=COLUMNS)
        print(name, len(labels), "missing fraction at prediction", np.isnan(x[idx[:, -1]]).mean(), flush=True)


if __name__ == "__main__":
    prepare()
