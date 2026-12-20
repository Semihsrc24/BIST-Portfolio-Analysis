"""Date-blocked two-sample checks. Only training rows may receive weights."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


REPORTS = Path(__file__).resolve().parents[1] / "reports" / "adversarial"
FORBIDDEN = {"actual", "y", "label", "target", "target_date", "entry", "exit", "next_return",
             "actual_return", "time", "date", "symbol", "row", "idx", "code", "seen", "predicted"}


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def period_blocks(dates):
    """Keep every symbol and every timestamp in a session in the same fold."""
    days, day = np.unique(dates, return_inverse=True)
    cut = 2 * len(days) // 3
    domain = day >= cut
    block = np.where(domain, (day-cut)*3 // max(1, len(days)-cut), day*3 // max(1, cut))
    return days, domain, block


def screen(x, dates, columns, *, train=None):
    """Compare earlier and later feature distributions without any target.

    On download this is descriptive only. On fit, pass the exact training indices.
    No validation or test row is used to fit a detector or derive a threshold.
    """
    if len(x) != len(dates) or x.shape[1] != len(columns) or len(set(columns)) != len(columns):
        raise ValueError("Feature alignment error")
    if FORBIDDEN.intersection(c.lower() for c in columns):
        raise ValueError("Labels, timestamps and identifiers are not features")
    rows = np.arange(len(x)) if train is None else np.asarray(train)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or (rows < 0).any() or (rows >= len(x)).any():
        raise ValueError("Expected row indices")
    dates = np.asarray(dates)[rows].astype("datetime64[D]")
    if np.isnat(dates).any():
        raise ValueError("Missing session")
    days, recent, fold = period_blocks(dates)
    weights = np.ones(len(rows), np.float32)
    report = dict(scope="download" if train is None else "train", rows=len(rows), days=len(days),
                  status="insufficient_history", auc=None, downweighted=0)
    if len(days):
        report.update(first=str(days[0]), last=str(days[-1]))
    if len(days) < 12 or min(np.bincount(2*fold + recent, minlength=6)) < 10:
        return weights, report
    rng = np.random.default_rng(814)
    scores = np.empty(len(rows))
    gains = np.zeros(len(columns))
    auc = []
    for k in range(3):
        left = np.flatnonzero((fold != k) & ~recent)
        right = np.flatnonzero((fold != k) & recent)
        n = min(25000, len(left), len(right))
        fit = np.r_[rng.choice(left, n, replace=False), rng.choice(right, n, replace=False)]
        model = lgb.LGBMClassifier(n_estimators=55, num_leaves=10, min_child_samples=min(80, n//4),
                                   n_jobs=3, random_state=814, deterministic=True, force_col_wise=True,
                                   verbosity=-1)
        model.fit(x[rows[fit]], recent[fit])
        gains += model.booster_.feature_importance(importance_type="gain")
        test = np.flatnonzero(fold == k)
        for start in range(0, len(test), 50000):
            batch = test[start:start+50000]
            scores[batch] = model.booster_.predict(x[rows[batch]], num_threads=3)
        auc.append(float(roc_auc_score(recent[test], scores[test])))
    mean = float(np.mean(auc))
    strong = mean >= .75 and min(auc) >= .65
    if train is not None and strong:
        # Approximate a density ratio with equal class priors. Preserve all labels,
        # retain at least half weight and leave the recent reference period intact.
        p = scores[~recent]
        weights[~recent] = np.clip(p / np.maximum(1-p, 1e-6), .5, 1.)
    report.update(status="drift" if strong else "ok", auc=mean, fold_auc=auc,
                  recent_from=str(days[2*len(days)//3]), recent_rows=int(recent.sum()),
                  downweighted=int((weights < 1).sum()), mean_weight=float(weights.mean()),
                  drivers=[columns[i] for i in np.argsort(-gains)[:7] if gains[i] > 0])
    return weights, report


def training_weights(x, dates, columns, train, name):
    weights, report = screen(x, dates, columns, train=train)
    write_report(REPORTS / f"{name}.json", report)
    return weights


def indexed_weights(x, dates, columns, train, name):
    """Weights indexed by original row for shuffled mini-batches. Never train on holdout rows."""
    weights = np.zeros(len(x), np.float32)
    weights[train] = training_weights(x, dates, columns, train, name)
    return weights
