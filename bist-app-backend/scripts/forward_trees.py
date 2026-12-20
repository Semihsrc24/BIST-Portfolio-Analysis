"""Expanding-window validation. Train a technical baseline and two extensions."""
import json
import lightgbm as lgb
import numpy as np
from .forward_data import CACHE, WEIGHTS, OUT, history, enrich, study_weights
from .v2_evaluate import metrics


def folds(date):
    days = np.unique(date)
    if len(days) < 40:
        raise ValueError("Not enough sessions")
    for stop in (-30, -20, -10):
        valid = days[stop:stop+10 if stop < -10 else None]
        yield np.flatnonzero(date < valid[0]), np.flatnonzero(np.isin(date, valid))


def fit_tree(x, y, weights):
    booster = lgb.LGBMClassifier(n_estimators=145, learning_rate=.055, num_leaves=23,
            min_child_samples=175, reg_lambda=12., n_jobs=4, random_state=812,
            colsample_bytree=.9, deterministic=True, force_col_wise=True, verbosity=-1)
    return booster.fit(x, y, sample_weight=weights).booster_


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    WEIGHTS.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    d = enrich(history())
    legacy = np.load(CACHE / "legacy.npz", allow_pickle=False)
    report = dict(coverage=d["coverage"], folds=[])
    print(report, flush=True)
    for i, (train, valid) in enumerate(folds(d["date"])):
        val_dates = d["date"][valid].astype("datetime64[D]")
        targets = d["y"][valid]
        results = dict(start=str(val_dates.min()), end=str(val_dates.max()), train=len(train),
                       validation=len(valid), scores={})
        full_weights = study_weights(d, train, f"forward_{i}", "full")[train]
        for name in (["full"] if i < 2 else ["tech","full","extended"]):
            features = d["tech" if name=="tech" else "full"]
            x, y = features[train], d["y"][train]
            weights = study_weights(d, train, "forward_tech", "tech")[train] if name=="tech" else full_weights
            if name=="extended":
                x = np.concatenate([legacy["full"], x])
                y = np.concatenate([legacy["y"], y])
                weights = np.r_[legacy.get("weights", np.ones(len(legacy["y"]))), weights]
            booster = fit_tree(x, y, weights)
            p = booster.predict(features[valid], num_threads=4)
            m = metrics(targets, p.argmax(1))
            results["scores"][name] = m
            print(i, name, m["accuracy"], m["classes"]["AL"],flush=True)
            if i == 2:
                booster.save_model(str(WEIGHTS / f"{name}.txt"))
                np.save(CACHE / f"{name}.npy", p)
        report["folds"].append(results)
    (OUT/"walk.json").write_text(json.dumps(report, indent=2,allow_nan=False))


if __name__=="__main__":
    main()
