"""Test a daily market-wide class forecast on the unchanged rolling panel."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesRegressor

from package.features import DOWN, UP, HORIZON
from package.sequence_data import DATA
from .rolling import training_universe
from .train_kap import compare


def observations(prices):
    # Construct features from all stocks with quotes at t, even if their next quote is missing.
    close = prices.loc[prices.volume > 0].pivot(index="date", columns="symbol", values="close").sort_index()
    daily = close.pct_change(fill_method=None)
    signals = pd.DataFrame(index=close.index)
    for horizon in (1, 5, 20, 60):
        ret = close.pct_change(horizon, fill_method=None)
        signals[f"breadth_{horizon}"] = (ret > 0).astype(float).where(ret.notna()).mean(axis=1)
        signals[f"median_{horizon}"] = ret.median(axis=1)
        signals[f"dispersion_{horizon}"] = ret.clip(-.35, .35).std(axis=1)
    for horizon in (5, 20, 60):
        risk = daily.rolling(horizon).std().median(axis=1)
        signals[f"risk_{horizon}"] = risk
        signals[f"common_{horizon}"] = daily.mean(axis=1).rolling(horizon).std() / risk.clip(lower=.001)
    ret = (close.shift(-HORIZON) / close - 1).round(10)
    valid = close.notna().rolling(HORIZON + 1).sum().shift(-HORIZON).eq(HORIZON + 1)
    sell = (ret <= DOWN).astype(float).where(valid).mean(axis=1)
    buy = (ret >= UP).astype(float).where(valid).mean(axis=1)
    targets = pd.DataFrame(dict(sell=sell, hold=1 - sell - buy, buy=buy), index=close.index)
    through = close.index.to_series().shift(-HORIZON)
    return signals, targets, through


def run():
    tickers = training_universe()
    prices = pd.read_csv(DATA / "current/prices.csv.gz", parse_dates=["date"])
    panel = pd.read_csv(DATA / "rolling_predictions.csv.gz", parse_dates=["date", "target_date"])
    if tickers.intersection(panel.loc[panel.panel != "recent", "symbol"]):
        raise ValueError("Reserved stock in training")
    x, y, end = observations(prices[prices.symbol.isin(tickers)])
    base = panel[["sell", "hold", "buy"]].to_numpy()
    forecast = np.zeros_like(base)
    months = []
    for _, section in panel.groupby(panel.date.dt.to_period("M")):
        first = section.date.min()
        use = (end < first) & x.notna().all(axis=1) & y.notna().all(axis=1)
        model = ExtraTreesRegressor(n_estimators=160, min_samples_leaf=45, max_features=.65,
                                    n_jobs=3, random_state=42)
        model.fit(x.loc[use], y.loc[use])
        expected = model.predict(x.loc[section.date])
        # Blend on the log-odds scale, limiting the effect of a single market signal.
        shift = .5 * np.log(expected.clip(.01) / y.loc[use].mean().to_numpy())
        forecast[section.index] = softmax(np.log(base[section.index]) + shift.clip(-.25, .25), axis=1)
        months.append(dict(start=str(first.date()), last_target=str(end[use].max().date()), days=int(use.sum())))
    result = dict(months=months, previous=compare(panel, base), breadth=compare(panel, forecast))
    Path("reports/breadth.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key in ("previous", "breadth"):
        print(key, [(k, v["correct"], round(v["accuracy"], 5)) for k, v in result[key].items()])


if __name__ == "__main__":
    run()
