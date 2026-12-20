"""Exploratory model with local price transitions, dispersion and regime features."""
import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from catboost.utils import get_gpu_device_count
from .global_prices import RUN as BASE
from .global_regime import OUT, WEIGHTS
from .global_boost import dataset
from .global_select import select, decision
from .forward_data import CACHE
from .v2_evaluate import metrics
from package.intraday import DATA


def transitions(seq,ends):
    """Condition on past transitions within each 50-bar window, never on the next label."""
    pieces=[]
    for start in range(0,len(ends),16384):
        ix=ends[start:start+16384,None]+np.arange(-49,1)
        close=np.round(seq[ix,6].astype(float),4)
        delta=np.round(np.diff(close,axis=1),4)
        signs=np.sign(delta)
        cond=signs[:,:-1]==signs[:,-1:]
        same=(close==close[:,-1:])
        z=[same.sum(1),same[:,-6:].sum(1),cond.sum(1)]
        for v in (-1,0,1):
            z.append(((signs[:,1:]==v)&cond).sum(1)/(1+cond.sum(1)))
            z.append(((signs==v)&same[:,:-1]).sum(1)/(1+same[:,:-1].sum(1)))
        for n in (5,20,49):
            w=close[:,-n:]
            vol=seq[ix[:,-n:],5]
            z.extend([(w[:,-1]-w.mean(1))/np.maximum(w.std(1),.0001),
                      (w[:,1:]!=w[:,:-1]).sum(1),
                      (vol[:,-1]-vol.mean(1))/(.05+vol.std(1)),
                      (signs[:,-n+1:]*signs[:,-n:-1]).mean(1),
                      np.mean(seq[ix[:,-n:],4],1)])
        step=np.where(delta!=0,np.abs(delta),np.inf).min(1)
        z.extend([np.clip(delta[:,-1]/step,-12,12),np.abs(delta[:,-1])/(np.abs(delta).mean(1)+.0001),
                  (step/close[:,-1]).clip(0,.025),seq[ix[:,-1],3]*close[:,-1]/step,
                  (close[:,-1]-close[:,-3])/step])
        pieces.append(np.column_stack(z).astype(np.float32))
    return np.concatenate(pieces)


def augment(part,x):
    if part=="study":
        seq=np.load(DATA/"matrix/seq.npy",mmap_mode="r")
        ends=np.load(DATA/"matrix/minute_idx.npy")
    else:
        source=np.load(BASE/(part+"_sequence.npz"))
        seq,ends=source["seq"],source["idx"]
    z=transitions(seq,ends)
    if not np.isfinite(z).all():
        raise ValueError("Non-finite transitions")
    return np.column_stack([x,z])


def train():
    x,y,tr,va,weights=dataset()
    x=augment("study",x)
    old=np.load(CACHE/"legacy.npz")
    historical=np.full((len(old["y"]),x.shape[1]),np.nan,dtype=np.float32)
    historical[:,:62]=old["full"]
    params=json.loads((OUT/"search.json").read_text())["best"]
    model=CatBoostClassifier(**params,loss_function="MultiClass",random_seed=416,thread_count=4,
        task_type="GPU" if get_gpu_device_count() else "CPU",allow_writing_files=False,
        border_count=64,verbose=50)
    model.fit(np.concatenate([historical,x[tr]]),np.concatenate([old["y"],y[tr]]),
              sample_weight=np.r_[old.get("weights",np.ones(len(historical))),weights[tr]])
    model.save_model(str(WEIGHTS/"micro.cbm"))
    p=model.predict_proba(x[va],thread_count=4)
    policies=select(y[va],p,np.load(BASE/"net.npy"))
    report=dict(rows=len(tr)+len(historical),additional=len(historical),columns=x.shape[1],
                choices=policies)
    (OUT/"micro_policy.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return model,policies


def evaluate(model,policies):
    import torch
    from safetensors.torch import load_file
    from .global_neural import MacroNetwork, inputs, predict, DEVICE
    from .forward_score import backtest
    stats=np.load(WEIGHTS/"norm.npz")
    net=MacroNetwork(len(stats["center"]))
    net.load_state_dict(load_file(str(WEIGHTS/"net.safetensors")))
    net.to(DEVICE).eval()
    torch.set_num_threads(3)
    results={}
    for part in ("paired","fresh"):
        x=np.load(BASE/(part+"_global.npy"))
        bars=pd.read_csv(BASE/(part+"_predictions.csv.gz"),parse_dates=["time"])
        cat=model.predict_proba(augment(part,x),thread_count=4)
        neural=predict(net,inputs(part,x,stats["center"],stats["scale"]),np.arange(len(x)))
        for name,row in policies.items():
            _,pred=decision(cat,neural,row)
            bars["micro_"+name]=pred
        groups={part:bars}
        if part=="fresh":
            groups["unseen"]=bars.loc[~bars.seen]
        for key,g in groups.items():
            scores={}
            for name in policies:
                pred=g["micro_"+name].to_numpy()
                m=metrics(g.actual.to_numpy(),pred)
                scores[name]=dict(**m,simulation=backtest(g,pred,631,5.))
                print(key,name,m["accuracy"],m["classes"]["AL"],flush=True)
            results[key]=scores
        bars.to_csv(BASE/(part+"_micro.csv.gz"),index=False)
    (OUT/"micro.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    evaluate(*train())
