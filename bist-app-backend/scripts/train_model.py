"""Run from the backend directory with python -m scripts.train_model."""
import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score

from package.ensemble import BASE_CONTRACT, CONTRACT, MODEL_PATH, Ensemble, adjust, calibrate
from package.features import BASE_FEATURES, FEATURES, training_frame

CLASSES = [0, 1, 2]


def split(frame, start, end=None):
    # Purge by the actual target date for each stock, including suspensions.
    train = frame[frame.target_date < start]
    valid = frame[frame.date >= start]
    if end is not None:
        valid = valid[valid.date < end]
    if train.target.nunique() != 3 or valid.empty:
        raise ValueError("Not enough history or missing classes in training window")
    return train, valid


# Depth, boosting rounds, learning rate, half-life in calendar days.
CANDIDATES = {
    "original": (3, 100, .04, None),
    "extended": (3, 100, .04, None),
    "shallow": (2, 80, .035, None),
    "recent": (2, 80, .035, 730),
    "stumps": (1, 120, .035, None),
    "deep": (4, 160, .025, None),
}


def fit(train, name="extended", columns=None):
    depth, rounds, rate, half_life = CANDIDATES[name]
    if columns is None:
        columns = BASE_FEATURES if name == "original" else FEATURES
    x, y = train[columns], train.target
    weights = None
    if half_life:
        age = (train.date.max() - train.date).dt.days
        weights = np.exp2(-age / half_life)
        weights /= weights.mean()
    params = dict(n_estimators=rounds, learning_rate=rate, colsample_bytree=0.8,
                  reg_lambda=5, n_jobs=4, random_state=42)
    first = xgb.XGBClassifier(**params, max_depth=depth, min_child_weight=40, tree_method="hist")
    leaves = 9 if depth == 3 else 2 ** depth
    second = lgb.LGBMClassifier(**params, num_leaves=leaves, min_child_samples=100,
                               deterministic=True, force_col_wise=True, verbosity=-1)
    first.fit(x, y, sample_weight=weights)
    second.fit(x, y, sample_weight=weights)
    return Ensemble(first.get_booster(), second.booster_)


def metrics(y, proba, predicted=None):
    if predicted is None:
        predicted = proba.argmax(axis=1)
    result = {
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, labels=CLASSES, average="macro", zero_division=0),
        "log_loss": log_loss(y, proba, labels=CLASSES),
        "confusion_matrix": confusion_matrix(y, predicted, labels=CLASSES).tolist(),
    }
    if len(np.unique(y)) == 3:
        result["roc_auc_ovr_macro"] = float(roc_auc_score(y, proba, multi_class="ovr"))
    return result


def confidence_report(y, proba):
    """Fixed thresholds. Report all denominators, including empty selections."""
    observed = np.asarray(y)
    predicted = proba.argmax(axis=1)
    confidence = proba.max(axis=1)
    rows = []
    for cutoff in (.4, .45, .5, .55, .6, .65, .7):
        mask = confidence >= cutoff
        count = int(mask.sum())
        correct = int(np.sum(predicted[mask] == observed[mask]))
        rows.append(dict(threshold=cutoff, selected=count, correct=correct,
                         coverage=count / len(observed), accuracy=correct / count if count else None,
                         predicted_counts=np.bincount(predicted[mask], minlength=3).tolist()))
    return rows


def previous_model(train):
    """Frozen decision policy from the original three-class experiment."""
    model = fit(train, "original")
    model.temperature = 1.1
    model.class_weights = (1.7, 1.0, 1.1)
    return model


def evaluate_models(test, model, previous, forest, prior):
    current = model.predict_proba(test)
    original = previous.predict_proba(test)
    return {
        "prior": metrics(test.target, np.tile(prior, (len(test), 1))),
        "random_forest": metrics(test.target, forest.predict_proba(test[BASE_FEATURES])),
        "previous": metrics(test.target, original, previous.decide(original)),
        "previous_argmax": metrics(test.target, original),
        "ensemble": metrics(test.target, current, model.decide(current)),
        "confidence_thresholds": confidence_report(test.target, current),
    }


def describe(train, valid):
    return dict(train_rows=len(train), train_last_label=str(train.target_date.max().date()),
                eval_rows=len(valid), start=str(valid.date.min().date()), end=str(valid.date.max().date()))


def walk_forward(dev):
    dates = np.sort(dev.date.unique())
    boundaries = np.linspace(len(dates) // 2, len(dates), 4, dtype=int)
    predictions = {name: [] for name in CANDIDATES}
    targets, folds, windows = [], [], []
    for left, right in zip(boundaries, boundaries[1:]):
        train, valid = split(dev, dates[left], dates[right] if right < len(dates) else None)
        targets.append(valid.target.to_numpy())
        windows.append((valid, np.bincount(train.target) / len(train)))
        fold = describe(train, valid)
        fold["accuracy"] = {}
        for name in CANDIDATES:
            proba = fit(train, name).predict_proba(valid)
            predictions[name].append(proba)
            fold["accuracy"][name] = accuracy_score(valid.target, proba.argmax(axis=1))
        folds.append(fold)

    y = np.concatenate(targets)
    oof = {name: np.vstack(values) for name, values in predictions.items()}
    scores = {name: metrics(y, proba) for name, proba in oof.items()}
    best = max(scores, key=lambda name: (scores[name]["accuracy"], -scores[name]["log_loss"]))
    adjusted = {(180, 0.): oof[best]}
    for window in (60, 120, 180):
        for power in (.25, .5, .75, 1.):
            adjusted[window, power] = np.vstack([
                adjust(p, frame, prior, window, power)
                for p, (frame, prior) in zip(predictions[best], windows)
            ])
    accuracy = {k: accuracy_score(y, p.argmax(axis=1)) for k, p in adjusted.items()}
    choice = max(accuracy, key=accuracy.get)
    losses = {t: log_loss(y, calibrate(adjusted[choice], t), labels=CLASSES)
              for t in (0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0)}
    temperature = min(losses, key=losses.get)
    decision = dict(candidate=best, objective="accuracy", weights=(1., 1., 1.),
                    candidates=scores, window=choice[0], power=choice[1],
                    adaptation_accuracy={f"{w}_{p}": a for (w, p), a in accuracy.items()})
    return temperature, folds, losses, decision


def fit_forest(dev):
    forest = RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=10,
                                    class_weight="balanced_subsample", random_state=42, n_jobs=4)
    return forest.fit(dev[BASE_FEATURES], dev.target)


def fit_selected(frame, decision, temperature):
    model = fit(frame, decision["candidate"])
    model.temperature = temperature
    model.class_weights = tuple(decision["weights"])
    model.prior = tuple(np.bincount(frame.target) / len(frame))
    model.window = decision["window"]
    model.power = decision["power"]
    return model


def train_model(path: Path, model_path: Path, report_path: Path):
    raw = pd.read_csv(path)
    frame = training_frame(raw)
    dates = np.sort(frame.date.unique())
    if len(dates) < 100:
        raise ValueError("Need at least 100 distinct feature dates")
    dev, test = split(frame, dates[int(len(dates) * 0.8)])
    temperature, folds, scores, decision = walk_forward(dev)
    model = fit_selected(dev, decision, temperature)
    prior = np.bincount(dev.target, minlength=3) / len(dev)
    forest = fit_forest(dev)
    report = {
        "contract": BASE_CONTRACT if decision["candidate"] == "original" else CONTRACT,
        "decision": decision,
        "data_sha256_lf": hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "raw_rows": len(raw), "zero_volume_rows": int((raw.volume == 0).sum()),
        "symbols": sorted(frame.symbol.unique()), "labeled_rows": len(frame),
        "folds": folds, "validation_log_loss": scores, "temperature": temperature,
        "holdout": {
            **describe(dev, test),
            **evaluate_models(test, model, previous_model(dev), forest, prior),
        },
        "deployment_last_label": str(frame.target_date.max().date()),
    }
    # The serving model may use the test period only AFTER metrics are frozen.
    final_model = fit_selected(frame, decision, temperature)
    final_model.save(model_path)
    report["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/raw/bist_ohlcv_10y.csv"))
    parser.add_argument("--model-dir", type=Path, default=MODEL_PATH.parent)
    parser.add_argument("--report", type=Path, default=Path("reports/evaluation.json"))
    args = parser.parse_args()
    result = train_model(args.input, args.model_dir / MODEL_PATH.name, args.report)
    print(json.dumps(result["holdout"], indent=2))
