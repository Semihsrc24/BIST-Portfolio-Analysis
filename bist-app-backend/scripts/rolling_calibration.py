"""Build out-of-time technical probabilities for fitting a second-stage model."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from package.features import training_frame
from package.fundamentals import CLASSES
from package.ensemble import apply_market_multiplier, market_multiplier
from package.sequence_data import DATA
from .rolling import training_universe
from .train_model import fit_selected


def run():
    config = json.loads(Path("reports/evaluation.json").read_text())
    tickers = training_universe()
    prices = pd.read_csv(DATA / "current/prices.csv.gz")
    history = training_frame(prices[prices.symbol.isin(tickers)])
    rows = []
    validation = history[history.date >= "2023-01-01"]
    for month, section in validation.groupby(validation.date.dt.to_period("M")):
        start = section.date.min()
        train = history[history.target_date < start]
        model = fit_selected(train, config["decision"], config["temperature"])
        proba = model.predict_proba(section)
        adjusted = apply_market_multiplier(proba, market_multiplier(train, start, model.prior))
        keys = section[["date", "symbol", "target", "target_date"]].copy()
        keys["trained_through"] = train.target_date.max()
        keys[CLASSES] = adjusted
        rows.append(keys)
        print(month, len(train), len(section), round(np.mean(adjusted.argmax(1) == section.target), 4), flush=True)
    oof = pd.concat(rows)
    if not (oof.trained_through < oof.date).all() or oof.duplicated(["date", "symbol"]).any():
        raise ValueError("Invalid calibration history")
    oof.to_csv(DATA / "calibration.csv.gz", index=False)


if __name__ == "__main__":
    run()
