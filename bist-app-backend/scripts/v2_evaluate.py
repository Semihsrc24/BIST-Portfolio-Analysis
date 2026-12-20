"""Choose the decision policy on validation alone, then evaluate all eligible test rows once."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from package.v2 import DATA, MODEL, LABELS, COLUMNS
from package.routers.market import BIST30_SYMBOLS
from .v2_trees import load, splits, day

MIXES = {"xgb": [1,0,0], "lgb": [0,1,0], "lstm": [0,0,1],
         "trees": [.5,.5,0], "blend": [.375,.375,.25], "balanced": [.25,.25,.50]}


def metrics(y, pred):
    cm = np.bincount(3 * y.astype(int) + pred, minlength=9).reshape(3,3)
    right = cm.diagonal()
    precision = right / cm.sum(axis=0).clip(1)
    recall = right / cm.sum(axis=1).clip(1)
    f1 = 2 * right / (cm.sum(axis=0)+cm.sum(axis=1)).clip(1)
    summary = {name: dict(precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i]),
                          actual=int(cm[i].sum()), predicted=int(cm[:,i].sum())) for i,name in enumerate(LABELS)}
    return dict(rows=len(y), correct=int(right.sum()), accuracy=float(right.sum()/len(y)),
                macro_f1=float(f1.mean()), classes=summary, confusion_matrix=cm.tolist())


def select(y, predictions):
    # Require both precision and recall via F1 and retain all classes in the objective.
    rows = []
    for name, p in predictions.items():
        for weight in [.95,1.,1.04,1.09,1.15]:
            labels = (p * [1,1,weight]).argmax(axis=1)
            m = metrics(y,labels)
            buy = m["classes"]["AL"]
            score = .50*m["accuracy"] + .20*m["macro_f1"] + .30*buy["f1"]
            rows.append(dict(model=name,buy_weight=weight,score=score,**m))
    eligible = [r for r in rows if r["classes"]["AL"]["recall"] >= .4]
    return max(eligible or rows,key=lambda row:row["score"]),rows


def close_metrics(close,actual_return,estimated_return):
    error = close.astype(float)*(estimated_return-actual_return)
    return dict(mae=float(np.abs(error).mean()),rmse=float(np.mean(error**2)**.5),
                mape=float(np.mean(np.abs(error/(close*(1+actual_return))))))


def main():
    dev, valid, test = splits()
    y, dates, codes = load("y"), load("date"), load("code")
    scores = [np.load(DATA/f"{name}.npy",mmap_mode="r") for name in ["xgb","lgb","lstm"]]
    def candidates(ii):
        predictions = [s[ii,:3].astype(float) for s in scores]
        if not all(np.isfinite(p).all() and np.allclose(p.sum(1),1.,atol=1e-5) for p in predictions):
            raise ValueError("Invalid probabilities")
        return {name:sum(w*p for w,p in zip(weights,predictions)) for name,weights in MIXES.items()}
    choice, trials = select(y[valid], candidates(valid))
    files = ["xgb.ubj","lgb.txt","lstm.json","lstm.safetensors","news.json.gz"]
    policy = dict(model=choice["model"],mix=MIXES[choice["model"]],buy_weight=choice["buy_weight"],
                  labels=LABELS,columns=COLUMNS,trained_until="2022-12-31",validated_until="2024-12-31",
                  sha256={s:hashlib.sha256((MODEL/s).read_bytes()).hexdigest() for s in files})
    (MODEL/"policy.json").write_text(json.dumps(policy,indent=2))
    print("Frozen choice",choice["model"],choice["buy_weight"], flush=True)
    # Test targets are consulted only after the policy is frozen.
    probas = candidates(test)
    truth = y[test]
    p = probas[choice["model"]]
    pred = (p*[1,1,choice["buy_weight"]]).argmax(axis=1)
    report = dict(policy=policy, validation=choice, experiments=trials,
                  train=len(dev), validation_count=len(valid), test_count=len(test),
                  purged=len(y)-len(dev)-len(valid)-len(test),
                  populations={}, alternatives={}, test=metrics(truth,pred))
    for key,proba in probas.items():
        report["alternatives"][key] = metrics(truth,proba.argmax(axis=1))
    for k,name in enumerate(LABELS):
        report["alternatives"]["always_"+name] = metrics(truth,np.full(len(truth),k))
    watchlist = np.isin(codes[test], [s+".IS" for s in BIST30_SYMBOLS])
    test_dates = dates[test]
    test_symbols = codes[test]
    windows = dict(watchlist=watchlist, new_symbols=~np.isin(test_symbols,np.unique(codes[dev])),
                   year2025=test_dates<day("2026-01-01"),year2026=test_dates>=day("2026-01-01"))
    for key,mask in windows.items():
        if mask.any():
            report["populations"][key] = metrics(truth[mask],pred[mask])
    report["coverage"] = dict(test_stocks=len(set(test_symbols)),test_days=len(set(test_dates)),
                              first=str(np.datetime64(int(test_dates.min()),"D")),
                              last=str(np.datetime64(int(test_dates.max()),"D")),
                              last_outcome=str(np.datetime64(int(load("target_date")[test].max()),"D")),
                              with_news=int(np.count_nonzero(load("x")[test,-1])))
    actual = load("next_return")[test]
    close = load("close")[test]
    report["next_close"] = {"lstm":close_metrics(close,actual,scores[2][test,3]),
                            "last_close":close_metrics(close,actual,0.)}
    frame = pd.DataFrame(dict(symbol=test_symbols,date=test_dates.astype("datetime64[D]"),
                              actual=truth,predicted=pred,sell=p[:,0],hold=p[:,1],buy=p[:,2]))
    frame.to_csv(DATA/"predictions.csv.gz",index=False,float_format="%.7g")
    Path("reports/v2_results.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report["test"],report["coverage"],report["next_close"])


if __name__=="__main__":
    main()
