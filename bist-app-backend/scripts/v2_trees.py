"""Fit only on finalized outcomes from 2000-2022; output unscored probability matrices."""
import json
from pathlib import Path

import lightgbm as lgb
import xgboost as xgb
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from package.v2 import DATA, MODEL, COLUMNS
from package.adversarial import training_weights


def day(d):
    return int(np.datetime64(d, "D").astype(np.int64))


def load(name):
    return np.load(DATA / "matrix" / (name + ".npy"), mmap_mode="r", allow_pickle=False)


def splits():
    start, boundary = day("2023-01-01"), day("2025-01-01")
    t, end = load("date"), load("target_date")
    dev = np.flatnonzero(end < start)
    valid = np.flatnonzero((t >= start) & (end < boundary))
    test = np.flatnonzero(t >= boundary)
    if end[dev].max() >= t[valid].min() or end[valid].max() >= t[test].min():
        raise RuntimeError("Boundary overlap")
    return dev, valid, test


def drift(x, t, dev, valid):
    # Diagnostic only. Test days are not consulted when choosing predictors.
    rng = np.random.default_rng(662)
    ref = dev[t[dev] >= day("2018-01-01")]
    n = min(55000, len(ref), len(valid))
    indices = np.r_[rng.choice(ref,n,replace=False),rng.choice(valid,n,replace=False)]
    y = np.repeat([0,1],n)
    # Block split by calendar week: no stock from a testing week in the detector fit.
    test = (t[indices] // 7) % 4 == 1
    detector = lgb.LGBMClassifier(n_estimators=65, num_leaves=12, n_jobs=3, random_state=9, verbosity=-1)
    detector.fit(x[indices[~test]],y[~test])
    prob = detector.booster_.predict(x[indices[test]], num_threads=3)
    idx = np.argsort(-detector.booster_.feature_importance(importance_type="gain"))[:7]
    anomaly = IsolationForest(n_estimators=80, max_samples=512, n_jobs=3, random_state=54)
    anomaly.fit(x[indices[:n]])
    suspicious = anomaly.score_samples(x[indices[:n]])
    order = np.argsort(suspicious)[:30]
    codes = load("code")
    result = dict(adversarial_auc=float(roc_auc_score(y[test],prob)), sample=2*n,
                  most_distinctive=[COLUMNS[i] for i in idx], outliers_for_review=[
                      dict(symbol=str(codes[i]), date=str(np.datetime64(int(t[i]),"D")),score=float(suspicious[o]))
                      for o,i in zip(order,indices[order])])
    Path("reports/v2_shift.json").write_text(json.dumps(result,indent=2))
    print("Adversarial AUC",result["adversarial_auc"],flush=True)


def main(live=False):
    dev, valid, test = splits()
    x, y, dates = load("x"), load("y"), load("date")
    folder = MODEL / "live" if live else MODEL
    if live:
        dev = np.arange(len(y))
    print("Rows",len(dev),len(valid),len(test),flush=True)
    folder.mkdir(exist_ok=True,parents=True)
    weights = np.exp2((dates[dev].astype(float) - dates[dev].max()) / 1461.)
    weights *= training_weights(x, dates, COLUMNS, dev, "daily_live" if live else "daily")
    weights = (weights / weights.mean()).astype(np.float32)
    eval_rows = np.r_[valid,test]
    if not np.isfinite(x).all():
        raise ValueError("Invalid matrix")
    for name in ("lgb", "xgb"):
        if name == "lgb":
            m = lgb.LGBMClassifier(n_estimators=140,learning_rate=.035,num_leaves=14,min_child_samples=450,
                                   colsample_bytree=.83,reg_lambda=12,n_jobs=4,random_state=87,
                                   deterministic=True,force_col_wise=True,verbosity=-1)
        else:
            m = xgb.XGBClassifier(n_estimators=140,learning_rate=.035,max_depth=4,min_child_weight=110,
                                  colsample_bytree=.83,reg_lambda=12,n_jobs=4,random_state=87,tree_method="hist")
        m.fit(x[dev],y[dev],sample_weight=weights)
        if not live:
            out = np.full((len(y),3),np.nan,dtype=np.float32)
        if name=="lgb":
            m.booster_.save_model(str(folder/"lgb.txt"))
            if not live:
                out[eval_rows] = m.booster_.predict(x[eval_rows],num_threads=4)
        else:
            m.get_booster().save_model(folder/"xgb.ubj")
            if not live:
                out[eval_rows] = m.predict_proba(x[eval_rows])
        if not live:
            np.save(DATA/(name+".npy"),out)
        print(name,"done",flush=True)
        del m
    if not live:
        drift(x,dates,dev,valid)


if __name__ == "__main__":
    main()
