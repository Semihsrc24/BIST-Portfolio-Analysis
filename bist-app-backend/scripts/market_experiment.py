"""Compare index/FX features on the three training-period validation folds."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from package.features import FEATURES, training_frame
from .train_model import fit, split, metrics


def context_features(frame, index, fx):
    out = frame.sort_values("date")
    for name, data in (("index", index), ("fx", fx)):
        quotes = data.sort_values("Date").drop_duplicates("Date").set_index("Date").Close
        features = pd.DataFrame(index=quotes.index.rename("date"))
        for n in (1, 5, 20):
            features[f"{name}_{n}d"] = quotes.pct_change(n)
        features[name + "_vol"] = quotes.pct_change().rolling(20).std()
        # The FX bar may close after the Istanbul equity market.
        out = pd.merge_asof(out, features.reset_index(), on="date", direction="backward",
                            allow_exact_matches=name == "index", tolerance=pd.Timedelta(days=7))
    for n in (1, 5, 20):
        out[f"excess_{n}d"] = out[f"return_{n}d"] - out[f"index_{n}d"]
    return out


def experiment():
    folder = Path("data/processed")
    quotes = [pd.read_csv(folder / file, parse_dates=["Date"]) for file in ("index.csv", "fx.csv")]
    frame = training_frame(pd.read_csv("data/raw/bist_ohlcv_10y.csv"))
    dates = np.sort(frame.date.unique())
    dev, _ = split(frame, dates[int(len(dates)*.8)])
    panel = context_features(dev, *quotes)
    columns = FEATURES + [c for c in panel if c not in dev]
    if panel[columns].isna().any().any():
        raise ValueError("Market history is incomplete")
    dates = np.sort(dev.date.unique())
    bounds = np.linspace(len(dates)//2, len(dates), 4, dtype=int)
    report = {}
    for name in ("extended", "shallow", "recent"):
        preds, labels, folds = [], [], []
        for a, b in zip(bounds, bounds[1:]):
            train, valid = split(panel, dates[a], dates[b] if b < len(dates) else None)
            model = fit(train, name, columns=columns)
            probs = model.predict_proba(valid)
            preds.append(probs)
            labels.append(valid.target)
            folds.append(float(np.mean(probs.argmax(axis=1) == valid.target)))
        report[name] = dict(folds=folds, **metrics(pd.concat(labels), np.vstack(preds)))
        print(name, report[name]["accuracy"], folds, report[name]["log_loss"])
    Path("reports/market_experiment.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    experiment()
