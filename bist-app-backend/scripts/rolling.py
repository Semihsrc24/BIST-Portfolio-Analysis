"""Refit trees on available monthly history. Freeze BERT weights before evaluation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from package.features import training_frame
from package.ensemble import market_multiplier, apply_market_multiplier
from package.hybrid import blend
from package.sequence_data import DATA
from .train_hybrid import align
from .train_model import fit_selected, metrics


def score(test, price, news, coef):
    forecasts = blend(price, news, coef)
    result = {}
    for name, mask in (("all", np.ones(len(test), dtype=bool)), ("watchlist", test.panel != "control")):
        y = test.target.to_numpy()[mask]
        result[name] = dict(rows=len(y), technical=metrics(y, price[mask]),
                            hybrid=metrics(y, forecasts[mask]),
                            correct=int((forecasts[mask].argmax(1) == y).sum()))
    return result


def training_universe():
    # Freeze the panel membership with its monthly results, including in the lightweight demo.
    return set(json.loads(Path("reports/rolling.json").read_text())["training_symbols"])


def run():
    config = json.loads(Path("reports/evaluation.json").read_text())
    fit = json.loads(Path("reports/sequence_fit.json").read_text())
    coef = np.array(fit["tree_news_weights"])
    tickers = set(pd.read_csv(DATA / "seq_train.csv.gz", usecols=["symbol"]).symbol)
    raw = pd.read_csv(DATA / "current/prices.csv.gz")
    history = training_frame(raw[raw.symbol.isin(tickers)])
    panels, scores = [], []
    for name in ("recent", "unseen_symbols", "control"):
        panel = pd.read_csv(DATA / f"seq_{name}.csv.gz", parse_dates=["date", "target_date"])
        if name != "recent" and tickers.intersection(panel.symbol):
            raise ValueError("Contaminated stock sample")
        source = "control" if name == "control" else "recent"
        news = pd.read_csv(DATA / f"bert_{source}.csv.gz")
        news["published_at"] = pd.to_datetime(news.published_at, utc=True, format="mixed")
        panels.append(panel.assign(panel=name))
        scores.append(align(panel, news))
    test = pd.concat(panels, ignore_index=True)
    news = np.concatenate(scores)
    prices = np.zeros((len(test), 3))
    adapted = np.zeros_like(prices)
    report = {"months": [], "training_symbols": sorted(tickers)}
    for _, period in test.groupby(test.date.dt.to_period("M")):
        start = period.date.min()
        train = history[history.target_date < start]
        model = fit_selected(train, config["decision"], config["temperature"])
        prices[period.index] = model.predict_proba(period)
        # Compare with an explicitly delayed correction for the recent market mix.
        multiplier = market_multiplier(train, start, model.prior)
        adapted[period.index] = apply_market_multiplier(prices[period.index], multiplier)
        row = dict(train_rows=len(train), through=str(train.target_date.max().date()),
                   start=str(start.date()), forecasts=len(period))
        report["months"].append(row)
        print(row, flush=True)
    for name, p in (("monthly", prices), ("adapted", adapted)):
        report[name] = score(test, p, news, coef)
        print(name, report[name]["all"]["hybrid"]["accuracy"], flush=True)
    # Store the chronological out-of-sample predictions, never in-sample fitted labels.
    held = test[["symbol", "date", "target_date", "panel", "target"]].copy()
    held[["sell", "hold", "buy"]] = blend(adapted, news, coef)
    held.to_csv(DATA / "rolling_predictions.csv.gz", index=False)
    Path("reports/rolling.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
