"""Learn KAP effects on completed outcomes only. Never change the evaluation population."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from package.features import training_frame
from package.fundamentals import (RATIOS, EVENTS, FEATURES, combine, design, factor_frame,
                                  load_tables)
from package.sequence_data import DATA
from .rolling import training_universe
from .train_model import metrics


def fit(history, factors, columns):
    # Isolate relative performance across stocks from the shared market move that day.
    # Shrink toward zero: the first available filing history is shorter than a year.
    x = pd.DataFrame(design(factors, columns))
    dates = history.date.to_numpy()
    y = pd.DataFrame(np.eye(3)[history.target.to_numpy()])
    x = (x - x.groupby(dates).transform("mean")).to_numpy()
    y = (y - y.groupby(dates).transform("mean")).to_numpy()
    weights = np.linalg.solve(x.T @ x + 5000 * np.eye(len(columns)), x.T @ y)
    return dict(columns=columns, weights=(weights * 3).tolist(), rows=len(history),
                trained_through=str(history.target_date.max().date()))


def compare(test, preds):
    scores = {}
    for label, mask in {"all": np.ones(len(test), dtype=bool), "watchlist": test.panel != "control",
                        "control": test.panel == "control"}.items():
        truth = test.target.to_numpy()[mask]
        p = preds[mask]
        scores[label] = dict(rows=len(truth), correct=int((truth == p.argmax(1)).sum()), **metrics(truth, p))
    return scores


def uncertainty(test, forecasts, block=10, samples=4000):
    """Circular block bootstrap. Keep all symbols of a day and overlapping horizons together."""
    values = {key: (p.argmax(1) == test.target.to_numpy()).astype(int) for key, p in forecasts.items()}
    daily = pd.DataFrame(dict(count=np.ones(len(test), dtype=int), **values)).groupby(test.date.to_numpy()).sum()
    n = len(daily)
    starts = np.random.default_rng(42).integers(n, size=(samples, (n + block - 1) // block))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(samples, -1)[:, :n]
    totals = daily.to_numpy()[indices].sum(axis=1)
    ratios = totals[:, 1:] / totals[:, :1]
    previous = ratios[:, list(values).index("previous")]

    def interval(draws):
        return np.quantile(draws, [.025, .975]).tolist()

    return dict(days=n, block=block, samples=samples, estimates={
        key: dict(accuracy=interval(row), difference=interval(row - previous))
        for key, row in zip(values, ratios.T)
    })


def coverage(test, forecasts, factors):
    recent = (factors.date - factors.published).dt.days.le(7)
    return {name: dict(rows=int(mask.sum()), correct={
        key: int((p[mask].argmax(1) == test.target.to_numpy()[mask]).sum())
        for key, p in forecasts.items()})
        for name, mask in {"report_within_week": recent, "other_days": ~recent,
                           "announcement_within_week": factors.count7 > 0, "no_recent_announcement": factors.count7 == 0}.items()}


def main():
    statements, events = load_tables()
    panel = pd.read_csv(DATA / "rolling_predictions.csv.gz", parse_dates=["date", "target_date"])
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    if panel.duplicated(["date", "symbol"]).any():
        raise ValueError("Duplicate evaluation keys")
    first = events.published.min().normalize()
    prices = pd.read_csv(DATA / "current/prices.csv.gz", parse_dates=["date"])
    # Retain a warmup well before the first event. Compute targets on the full session grid.
    history = training_frame(prices[prices.date >= first - pd.Timedelta(days=640)])
    history = history[history.date >= first + pd.Timedelta(days=30)].reset_index(drop=True)
    training_symbols = training_universe()
    if training_symbols.intersection(panel.loc[panel.panel != "recent", "symbol"]):
        raise ValueError("Reserved stock in training")
    hf = factor_frame(history, statements, events)
    tf = factor_frame(panel, statements, events)
    baseline = panel[["sell", "hold", "buy"]].to_numpy()
    scores = {"previous": baseline}
    monthly = []
    for name, cols in (("statements", RATIOS), ("disclosures", EVENTS), ("both", FEATURES)):
        predictions = np.zeros_like(baseline)
        for _, part in panel.groupby(panel.date.dt.to_period("M")):
            cutoff = part.date.min()
            use = (history.target_date < cutoff) & history.symbol.isin(training_symbols)
            if not use.any():
                raise ValueError("Missing pre-test history")
            params = fit(history[use], hf[use], cols)
            if name == "both":
                monthly.append(dict(start=str(cutoff.date()), last_target=params["trained_through"],
                                    train_rows=params["rows"], financial_rows=int(hf[use].report_id.notna().sum()),
                                    predictions=len(part)))
            predictions[part.index] = combine(baseline[part.index], tf.loc[part.index], params)
        scores[name] = predictions

    result = dict(first=str(panel.date.min().date()), last=str(panel.date.max().date()),
                  uncertainty=uncertainty(panel, scores), coverage=coverage(panel, scores, tf),
                  months=monthly, with_financials=int(tf.report_id.notna().sum()),
                  with_disclosures=int((tf.count30 > 0).sum()),
                  changed=int((scores["both"].argmax(1) != baseline.argmax(1)).sum()),
                  hold_accuracy=accuracy_score(panel.target, np.ones(len(panel))),
                  **{key: compare(panel, val) for key, val in scores.items()})
    for key in scores:
        print(key, [(k, v["correct"], round(v["accuracy"], 5)) for k, v in result[key].items()])
    Path("reports/kap.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
