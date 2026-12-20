"""Point-in-time KAP factors for the stock page and the chronological backtest."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from .sequence_data import DATA

KAP = DATA.parent / "v2/kap"
MODEL = Path(__file__).resolve().parents[1] / "saved_models" / "kap.json"
RATIOS = ["equity_ratio", "liability_equity", "current_ratio", "cash_ratio", "net_margin",
          "gross_margin", "sales_growth", "profit_assets", "profit_change_assets", "asset_growth"]
EVENTS = ["count7", "count30", "tone7", "tone30", "dividend", "buyback", "contract", "capital"]
FEATURES = RATIOS + EVENTS
MAX_AGE = 185
CLASSES = ["sell", "hold", "buy"]


def asof_statements(dates, statements):
    """A late restatement of an older quarter cannot overwrite a newer quarter."""
    order = ["published", "id"]
    chosen = []
    best = ()
    for row in statements.sort_values(order).itertuples():
        key = (row.year, row.quarter, row.consolidated, row.published, row.id)
        if key > best:
            chosen.append(row.Index)
            best = key
    right = statements.loc[chosen, ["published", "id", *RATIOS]].rename(columns={"id": "report_id"})
    left = pd.DataFrame({"date": pd.DatetimeIndex(dates).normalize(), "row": np.arange(len(dates))})
    return pd.merge_asof(left.sort_values("date"), right, left_on="date", right_on="published",
                         direction="backward", allow_exact_matches=False,
                         tolerance=pd.Timedelta(days=MAX_AGE)).sort_values("row").reset_index(drop=True)


def event_features(dates, events):
    """Open right boundary avoids using same-day and post-close disclosures."""
    times = pd.DatetimeIndex(dates).normalize()
    rows = events.sort_values("published").reset_index(drop=True)
    stamps = pd.DatetimeIndex(rows.published)
    stop = stamps.searchsorted(times, side="left")
    title = rows.title.str.lower()
    signals = {"dividend": "kar payı|kâr payı", "buyback": "geri alım",
               "contract": "yeni i̇ş i̇lişkisi|yeni iş ilişkisi|ihale", "capital": "sermaye artırımı"}
    out = {}
    for n in (7, 30):
        start = stamps.searchsorted(times - pd.Timedelta(days=n), side="left")
        count = stop - start
        sums = np.r_[0., rows.tone.cumsum().to_numpy()]
        out[f"count{n}"] = count
        out[f"tone{n}"] = (sums[stop] - sums[start]) / np.maximum(1, count)
        if n == 30:
            for name, pattern in signals.items():
                hits = np.r_[0, title.str.contains(pattern, na=False).cumsum().to_numpy()]
                out[name] = (hits[stop] > hits[start]).astype(float)
    return pd.DataFrame(out)


def factor_frame(frame, statements, events):
    result = []
    reports = {s: g for s, g in statements.groupby("symbol")}
    notices = {s: g for s, g in events.groupby("symbol")}
    for symbol, positions in frame.groupby("symbol").indices.items():
        dates = frame.iloc[positions].date
        balances = asof_statements(dates, reports.get(symbol, statements.iloc[:0]))
        news = event_features(dates, notices.get(symbol, events.iloc[:0]))
        result.append(pd.concat([balances, news], axis=1).assign(position=positions))
    return pd.concat(result).sort_values("position").reset_index(drop=True)


def load_tables():
    reports = pd.read_csv(KAP / "statements.csv", parse_dates=["published"])
    notices = pd.read_csv(KAP / "events.csv.gz", parse_dates=["published"])
    return reports, notices


def design(frame, columns):
    # Fixed, interpretable scales. Absent inputs contribute no logit shift.
    midpoint = dict(equity_ratio=.45, liability_equity=1.2, current_ratio=1.4, cash_ratio=.3,
                    net_margin=.06, gross_margin=.22, profit_assets=.025)
    scales = dict(equity_ratio=.25, liability_equity=2., current_ratio=1., cash_ratio=.6,
                  net_margin=.2, gross_margin=.2, sales_growth=.5, profit_assets=.08,
                  profit_change_assets=.06, asset_growth=.3)
    parts = []
    for name in columns:
        value = frame[name].to_numpy(float)
        if name in RATIOS:
            value = (value - midpoint.get(name, 0.)) / scales[name]
        elif name.startswith("count"):
            value = np.log1p(value)
        parts.append(np.nan_to_num(value, nan=0.).clip(-3, 3))
    return np.column_stack(parts)


def combine(probabilities, frame, params):
    x = design(frame, params["columns"])
    shift = x @ np.asarray(params["weights"])
    return softmax(np.log(np.clip(probabilities, 1e-12, 1)) + np.clip(shift, -.25, .25), axis=1)


def inputs(frame):
    p = frame[CLASSES].to_numpy()
    return np.column_stack([
        np.ones(len(p)),
        np.log(p[:, 0] / p[:, 1]), np.log(p[:, 2] / p[:, 1]),
        (frame.sell_share_180 - .25) * 10, (frame.quiet_share_180 - .35) * 10,
        (frame.log_vol_20 + 3.8) * 2, (frame.log_vol_120 + 3.8) * 2,
        (frame.log_range_60 + 3.5) * 2,
        frame.momentum_z, (frame.rsi14 - 50) / 20, frame.price_vs_sma50 * 5,
        (frame.close_location - .5) * 2,
    ]).clip(-3, 3)


def update(p, x, weights):
    return softmax(np.log(p) + (x @ weights).clip(-.25, .25), axis=1)


def kap_inputs(factors):
    # Separate the first seven calendar days after a report from the rest of the quarter.
    x = design(factors, FEATURES)
    days = (factors.date - factors.published).dt.days
    release = (days <= 7).astype(float).to_numpy()[:, None]
    return np.column_stack([x, release, x[:, :10] * release,
                            np.sign(factors.tone7) * np.log1p(factors.count7)])


@lru_cache(maxsize=1)
def assets():
    if not all(path.exists() for path in (KAP / "statements.csv", KAP / "events.csv.gz")):
        return None
    # V2 only displays statements. Never load the retired KAP price weights.
    return (*load_tables(), None)


def valid(params, day):
    return bool(params and params.get("version") == 1 and params.get("columns") == FEATURES
                and pd.Timestamp(params["trained_through"]) <= day <= pd.Timestamp(params["valid_until"]))


def calibrate_live(frame, technical, combined):
    """Return counterfactual no-news and news probabilities on the same calibration scale."""
    data = assets()
    if not data or not valid(data[2], pd.Timestamp(frame.date.iloc[-1]).normalize()):
        return technical, combined, False
    p = np.vstack([technical, combined])
    rows = pd.concat([frame.tail(1)] * 2, ignore_index=True)
    rows[CLASSES] = p
    out = update(p, inputs(rows), np.asarray(data[2]["weights"]))
    if not np.isfinite(out).all():
        raise ValueError("Invalid calibrated probabilities")
    return out[0], out[1], True


def lookup(symbol, day, probabilities, enable):
    data = assets()
    if not data:
        return probabilities, None
    statements, events, params = data
    day = pd.Timestamp(day).normalize()
    last_event = events.published.max()
    statements = statements[statements.symbol == symbol]
    if statements.empty and not events.symbol.eq(symbol).any():
        return probabilities, None
    events = events[(events.symbol == symbol) & (events.published < day)].sort_values("published")
    factors = factor_frame(pd.DataFrame({"date": [day], "symbol": [symbol]}), statements, events)
    row = factors.iloc[0]
    report = None
    if pd.notna(row.report_id):
        selected = statements.loc[statements.id == row.report_id].iloc[0]
        keys = ["id", "year", "quarter", "unit", "consolidated", "assets", "equity", "liabilities",
                "revenue", "profit", *RATIOS]
        report = json.loads(selected.reindex(keys).to_json())
        report["published"] = selected.published.isoformat()
    used = bool(enable and valid(params, day) and (report or row.count30))
    recent = events[events.published >= day - pd.Timedelta(days=30)].tail(3)
    result = dict(stale=last_event.normalize() < day - pd.Timedelta(days=1),
                  report=report, count_30d=int(row.count30), tone_30d=float(row.tone30) if row.count30 else None,
                  applied=used, as_of=day.date().isoformat(), data_through=last_event.date().isoformat(),
                  releases=[
                      dict(id=int(r.id), title=r.title, published=r.published.isoformat(), tone=float(r.tone))
                      for r in recent.itertuples()])
    if used:
        probabilities = update(probabilities[None, :], kap_inputs(factors), np.asarray(params["event_weights"]))[0]
        if not np.isfinite(probabilities).all():
            raise ValueError("Invalid KAP probabilities")
    return probabilities, result
