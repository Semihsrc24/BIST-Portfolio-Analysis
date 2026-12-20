"""TPE search on a development subset, followed by a full CatBoost fit."""
import json
import numpy as np
import pandas as pd
import optuna
from catboost import CatBoostClassifier
from catboost.utils import get_gpu_device_count
from .global_prices import RUN as BASE
from .global_regime import OUT, WEIGHTS
from .v2_evaluate import metrics
from package.adversarial import indexed_weights


def dataset():
    x=np.load(BASE/"study_global.npy",mmap_mode="r")
    frame=pd.read_csv(BASE/"study.csv.gz",parse_dates=["time"])
    train=np.flatnonzero(frame.time<"2026-12-02")
    valid=np.flatnonzero(frame.time>="2026-12-02")
    if len(train)!=683317 or len(valid)!=119016 or frame.time.max()>=pd.Timestamp("2026-12-16"):
        raise ValueError("Unexpected partition")
    names=json.loads((OUT/"columns.json").read_text())
    weights=indexed_weights(x,frame.time,names,train,"global")
    return x,frame.actual.to_numpy(int),train,valid,weights


def main():
    x,y,train,valid,weights=dataset()
    rng=np.random.default_rng(415)
    sample=rng.choice(train,160000,replace=False)
    check=rng.choice(valid,42000,replace=False)
    xt,yt,xv,yv=x[sample],y[sample],x[check],y[check]
    device="GPU" if get_gpu_device_count() else "CPU"
    print(device,x.shape,flush=True)
    def model(params):
        return CatBoostClassifier(**params, loss_function="MultiClass",task_type=device,random_seed=415,
              thread_count=3,border_count=64,verbose=False,allow_writing_files=False)
    def objective(trial):
        params=dict(depth=trial.suggest_int("depth",4,7),
                    iterations=trial.suggest_int("iterations",90,190,step=25),
                    learning_rate=trial.suggest_float("learning_rate",.04,.19,log=True),
                    l2_leaf_reg=trial.suggest_float("l2_leaf_reg",2,40,log=True))
        p=model(params).fit(xt,yt,sample_weight=weights[sample]).predict_proba(xv)
        m=metrics(yv,p.argmax(1))
        al=m["classes"]["AL"]
        trial.set_user_attr("metrics",[m["accuracy"],al["f1"],al["recall"]])
        score=.55*m["accuracy"]+.15*m["macro_f1"]+.20*al["f1"]+.10*al["recall"]
        print(trial.number,round(score,5),flush=True)
        return score
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=415,n_startup_trials=4))
    study.optimize(objective,n_trials=12)
    chosen=model(study.best_params).fit(x[train],y[train],sample_weight=weights[train])
    chosen.save_model(str(WEIGHTS/"cat.cbm"))
    np.save(BASE/"cat.npy",chosen.predict_proba(x[valid]))
    report=dict(device=device,best=study.best_params,trials=[dict(params=t.params,value=t.value,
                metrics=t.user_attrs["metrics"]) for t in study.trials])
    (OUT/"search.json").write_text(json.dumps(report,indent=2))
    print(report["best"])


if __name__=="__main__":
    main()
