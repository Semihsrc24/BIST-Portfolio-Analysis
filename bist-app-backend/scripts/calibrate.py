"""Offset multinomial regression on predictions made *before* each target was observed."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

from package.features import training_frame
from package.fundamentals import (factor_frame, load_tables, inputs, kap_inputs, update,
                                  MODEL, FEATURES, CLASSES)
from package.sequence_data import DATA
from .train_kap import compare, uncertainty, coverage
from .train_model import metrics


def fit(x, p, target, penalty):
    truth = np.eye(3)[np.asarray(target, dtype=int)]
    offset = np.log(p)

    def objective(flat):
        w = flat.reshape(-1, 3)
        log_p = log_softmax(offset + x @ w, axis=1)
        loss = -(truth * log_p).sum() + .5 * penalty * (flat @ flat)
        gradient = x.T @ (np.exp(log_p) - truth) + penalty * w
        return loss, gradient.ravel()

    result = minimize(objective, np.zeros(x.shape[1] * 3), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.reshape(-1, 3)


def run():
    oof = pd.read_csv(DATA / "calibration.csv.gz", parse_dates=["date", "target_date", "trained_through"])
    if not (oof.trained_through < oof.date).all():
        raise ValueError("Found in-sample predictions")
    archive = pd.read_csv(DATA / "current/prices.csv.gz", parse_dates=["date"])
    recent = archive[(archive.date >= "2021-01-01") & archive.symbol.isin(oof.symbol.unique())]
    history = training_frame(recent)
    keys = ["date", "symbol", "target_date", "target"]
    train = oof.merge(history, on=keys, how="left", validate="one_to_one")
    held = pd.read_csv(DATA / "rolling_predictions.csv.gz", parse_dates=["date", "target_date"])
    if set(oof.symbol).intersection(held[held.panel != "recent"].symbol):
        raise ValueError("Reserved symbol in training")
    panels = pd.concat([pd.read_csv(DATA / f"seq_{name}.csv.gz", parse_dates=["date", "target_date"])
                        for name in ("recent", "unseen_symbols", "control")])
    panel = held.merge(panels, on=keys, how="left", validate="one_to_one")
    x, test_x = inputs(train), inputs(panel)
    if not np.isfinite(x).all() or not np.isfinite(test_x).all():
        raise ValueError("Non-finite calibration input")
    p = train[CLASSES].to_numpy()
    base = panel[CLASSES].to_numpy()
    result = dict(validation=[], months=[])
    # Annual checks on earlier outcomes, strictly before the first development panel.
    for year in [2024, 2025, 2026]:
        start = pd.Timestamp(year, 1, 1)
        dev = train.target_date < start
        mask = (train.date.dt.year == year) & (train.target_date < panel.date.min())
        weights = fit(x[dev], p[dev], train.target[dev], len(train[dev]) * .02)
        candidate = update(p[mask], x[mask], weights)
        result["validation"].append(dict(year=year, count=int(mask.sum()),
                                         previous=metrics(train.target[mask], p[mask]),
                                         adjusted=metrics(train.target[mask], candidate)))
    statements, events = load_tables()
    start = events.published.min().normalize() + pd.Timedelta(days=30)
    observed = train[train.date >= start].reset_index(drop=True)
    factors = kap_inputs(factor_frame(observed, statements, events))
    aligned = factor_frame(panel, statements, events)
    test_factors = kap_inputs(aligned)
    forecasts = {key: np.zeros_like(base) for key in ("calibrated", "event_model", "joint")}
    for _, part in panel.groupby(panel.date.dt.to_period("M")):
        start = part.date.min()
        dev = train.target_date < start
        weights = fit(x[dev], p[dev], train.target[dev], int(dev.sum()) * .02)
        use = observed.target_date < start
        w = fit(factors[use], observed.loc[use, CLASSES].to_numpy(), observed.target[use], 3000)
        idx = part.index
        forecasts["calibrated"][idx] = update(base[idx], test_x[idx], weights)
        forecasts["event_model"][idx] = update(base[idx], test_factors[idx], w)
        forecasts["joint"][idx] = update(forecasts["calibrated"][idx], test_factors[idx], w)
        result["months"].append(dict(start=str(start.date()), through=str(train.target_date[dev].max().date()),
                                     rows=int(dev.sum()), event_rows=int(use.sum())))
    scores = dict(previous=base, **forecasts)
    result.update(uncertainty=uncertainty(panel, scores), coverage=coverage(panel, scores, aligned))
    for key, val in scores.items():
        result[key] = compare(panel, val)
        print(key, [(k, v["correct"], round(v["accuracy"], 5)) for k, v in result[key].items()])
    # Fit serving weights only after all evaluation forecasts have been finalized.
    through = train.target_date.max()
    if through != archive.date.max():
        raise ValueError("Refresh rolling calibration before fitting the serving weights")
    live = dict(version=1, columns=FEATURES, trained_through=str(through.date()),
                valid_until=str((events.published.max().normalize() + pd.Timedelta(days=7)).date()),
                rows=len(train), event_rows=len(observed), symbols=train.symbol.nunique(),
                weights=fit(x, p, train.target, len(train) * .02).tolist(),
                event_weights=fit(factors, observed[CLASSES].to_numpy(), observed.target, 3000).tolist())
    result["live"] = live
    MODEL.parent.mkdir(exist_ok=True)
    tmp = MODEL.with_suffix(".tmp")
    tmp.write_text(json.dumps(live, indent=2, allow_nan=False) + "\n")
    tmp.replace(MODEL)
    Path("reports/calibration.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
