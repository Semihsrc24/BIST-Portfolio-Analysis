"""Evaluate a frozen model strictly after its last training label."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from package.ensemble import Ensemble, MODEL_PATH
from package.features import training_frame
from package.quality import clean_prices
from .train_model import describe, evaluate_models, fit_forest, previous_model


def evaluate(history, recent, unseen=None):
    report = json.loads(Path("reports/evaluation.json").read_text())
    if hashlib.sha256(history.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != report["data_sha256_lf"]:
        raise ValueError("Training file differs from the evaluation report")
    if hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != report["model_sha256"]:
        raise ValueError("The frozen model does not match its evaluation report")
    model = Ensemble.load(MODEL_PATH)
    if list(model.class_weights) != report["decision"]["weights"] or model.temperature != report["temperature"]:
        raise ValueError("Model and report settings differ")
    dev = training_frame(pd.read_csv(history))
    prior = np.bincount(dev.target, minlength=3) / len(dev)
    forest = fit_forest(dev)
    previous = previous_model(dev)

    def evaluate_file(path, new_symbols=False):
        raw = pd.read_csv(path)
        _, stats = clean_prices(raw)
        frame = training_frame(raw)
        test = frame[frame.date > dev.target_date.max()]
        if test.empty:
            raise ValueError("No new labeled sessions")
        if new_symbols and set(test.symbol) & set(dev.symbol):
            raise ValueError("Unseen evaluation includes a training symbol")
        return {
            **describe(dev, test),
            "last_label": str(test.target_date.max().date()),
            "symbols": sorted(test.symbol.unique()),
            "data_sha256_lf": hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "quality": stats,
            **evaluate_models(test, model, previous, forest, prior),
        }

    result = evaluate_file(recent)
    if unseen:
        result["unseen"] = evaluate_file(unseen, new_symbols=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=Path("data/raw/bist_ohlcv_10y.csv"))
    parser.add_argument("--recent", type=Path, default=Path("data/processed/recent.csv"))
    parser.add_argument("--unseen", type=Path, help="Optional file with new symbols only")
    args = parser.parse_args()
    result = evaluate(args.history, args.recent, args.unseen)
    Path("reports/forward.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["ensemble"], indent=2))
