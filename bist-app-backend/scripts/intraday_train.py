"""Chronological training. Freeze both policies without scoring the test dates."""
import argparse
import json
from pathlib import Path
import hashlib

import numpy as np
import lightgbm as lgb
import xgboost as xgb
import torch
from safetensors.torch import save_file

from package.intraday import DATA,MODEL,REPORT,STEPS,WINDOW
from package.adversarial import training_weights
from package.v2_net import SequenceModel
from .v2_evaluate import MIXES, select
from .v2_trees import day

VALID = day("2026-11-02")
TEST = day("2026-11-23")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(task,key):
    return np.load(DATA/"matrix"/f"{task}_{key}.npy",mmap_mode="r",allow_pickle=False)


def splits(t,end):
    train = np.flatnonzero(end<VALID)
    valid = np.flatnonzero((t>=VALID)&(end<TEST))
    test = np.flatnonzero(t>=TEST)
    if min(len(train),len(valid),len(test))==0 or end[train].max()>=t[valid].min() or end[valid].max()>=t[test].min():
        raise ValueError("Invalid temporal boundary")
    return train,valid,test


def windows(seq,idx):
    steps = torch.arange(1-WINDOW,1,device=seq.device)
    batch = seq[idx[:,None]+steps]
    # Never read prices outside the fifty-bar window, including at day boundaries.
    batch[:,0,:2] = 0.
    batch[:,:,:4] *= 250.
    batch[:,:,4] -= .5
    batch[:,:,5] = (batch[:,:,5]-batch[:,:,5].mean(dim=1,keepdim=True))*.5
    batch[:,:,6] = (batch[:,:,6]/batch[:,-1:,6]-1.)*50.
    batch[:,:,7] -= .5
    return batch.clamp(-8.,8.)


def recurrent(task,train,evaluate,dst,weights):
    torch.manual_seed(270)
    torch.set_num_threads(3)
    rng = np.random.default_rng(270)
    data=np.load(DATA/"matrix/seq.npy",allow_pickle=False)
    seq = torch.from_numpy(data).to(DEVICE)
    positions=torch.as_tensor(load(task,"idx").copy(),device=DEVICE,dtype=torch.long)
    net=SequenceModel(len(STEPS)).to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    scale=300. if task=="minute" else 12.
    target = torch.tensor(load(task,"y")[train],dtype=torch.long,device=DEVICE)
    reg = torch.tensor(load(task,"change")[train],device=DEVICE)*scale
    indices=positions[train]
    weights=torch.tensor(weights,device=DEVICE)
    batch_size=768 if task=="minute" else 128
    losses=[]
    for epoch in range(6 if task=="minute" else 12):
        order=rng.permutation(len(train))
        total=torch.zeros(1,device=DEVICE)
        for j in range(0,len(order),batch_size):
            rows=torch.as_tensor(order[j:j+batch_size],device=DEVICE)
            xb=windows(seq,indices[rows])
            opt.zero_grad(set_to_none=True)
            score=net(xb)
            loss=torch.nn.functional.cross_entropy(score[:,:3],target[rows],reduction="none")
            loss+=.15*torch.nn.functional.smooth_l1_loss(score[:,3],reg[rows],reduction="none")
            loss=(loss*weights[rows]).sum()/weights[rows].sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total += loss.detach()*len(rows)
        losses.append(float(total.item()/len(order)))
        if not np.isfinite(losses[-1]):
            raise ValueError("Non-finite training loss")
        print(task,DEVICE,epoch+1,round(losses[-1],5),flush=True)
    net.eval()
    out=np.empty((len(evaluate),4),np.float32)
    with torch.inference_mode():
        for i in range(0,len(evaluate),1024):
            sample=positions[evaluate[i:i+1024]]
            score=net(windows(seq,sample))
            out[i:i+1024,:3]=score[:,:3].softmax(1).cpu().numpy()
            out[i:i+1024,3]=score[:,3].cpu().numpy()/scale
    save_file(net.cpu().state_dict(),dst/"lstm.safetensors")
    return out,dict(loss=losses,scale=scale,device=DEVICE,sequence=STEPS,window=WINDOW)


def train_model(task):
    dst=MODEL/task
    dst.mkdir(parents=True,exist_ok=True)
    t=load(task,"date")
    end=t if task=="minute" else load(task,"end")
    train,valid,test=splits(t,end)
    query=np.r_[valid,test]
    print(task,len(train),len(valid),len(test),flush=True)
    data=load(task,"x")
    y=load(task,"y")
    if not np.isfinite(data).all() or np.unique(y[train]).size!=3:
        raise ValueError("Check data coverage")
    columns=json.loads((REPORT/"audit.json").read_text())["columns"]
    weights=training_weights(data,t,columns,train,task)
    common=dict(n_estimators=120 if task=="minute" else 85,learning_rate=.045,
                n_jobs=4,random_state=270,colsample_bytree=.86,reg_lambda=12.)
    xgb_model=xgb.XGBClassifier(**common,max_depth=4 if task=="minute" else 3,
                                min_child_weight=60 if task=="minute" else 25,tree_method="hist")
    xgb_model.fit(data[train],y[train],sample_weight=weights)
    px=xgb_model.predict_proba(data[query])
    xgb_model.get_booster().save_model(dst/"xgb.ubj")
    del xgb_model
    print(task,"XGBoost done",flush=True)
    gbm=lgb.LGBMClassifier(**common,num_leaves=15 if task=="minute" else 7,
                            min_child_samples=250 if task=="minute" else 75,deterministic=True,
                            force_col_wise=True,verbosity=-1)
    gbm.fit(data[train],y[train],sample_weight=weights)
    pl=gbm.booster_.predict(data[query],num_threads=4)
    gbm.booster_.save_model(str(dst/"lgb.txt"))
    del gbm
    print(task,"LightGBM done",flush=True)
    pr,config=recurrent(task,train,query,dst,weights)
    all_p=np.stack([px,pl,pr[:,:3]],axis=1)
    if not np.isfinite(all_p).all() or not np.allclose(all_p.sum(2),1.,atol=1e-5):
        raise ValueError("Invalid probabilities")
    def mix(w):
        return (all_p*np.asarray(w)[None,:,None]).sum(1)
    best,options=select(y[valid],{k:mix(w)[:len(valid)] for k,w in MIXES.items()})
    def span(idx):
        def date(v):
            return str(np.datetime64(int(v),"D"))
        return dict(rows=len(idx),first=date(t[idx].min()),last=date(t[idx].max()),
                    last_label=date(end[idx].max()),days=len(np.unique(t[idx])))
    meta=dict(task=task,train=span(train),validation=span(valid),test=span(test),
              excluded=len(t)-len(train)-len(query),net=config,
              selected=best["model"],mix=MIXES[best["model"]],buy_weight=best["buy_weight"],
              columns=columns,
              sha256={name:hashlib.sha256((dst/name).read_bytes()).hexdigest()
                      for name in ("lgb.txt","xgb.ubj","lstm.safetensors")})
    fusion_trials=[]
    if task=="matched":
        daily=load(task,"prior")[valid].astype(float)
        if not np.allclose(daily.sum(1),1.) or not np.isfinite(daily).all():
            raise ValueError("Invalid daily scores")
        intra=mix(meta["mix"])[:len(valid)]
        fusion,fusion_trials=select(y[valid],{
            str(w):daily*w+intra*(1-w) for w in (.25,.50,.75)
        })
        meta["fusion"]=dict(daily=float(fusion["model"]),buy_weight=fusion["buy_weight"])
    (dst/"policy.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
    (REPORT/f"{task}_validation.json").write_text(json.dumps(
        dict(policy=meta,choices=options,fusion_trials=fusion_trials),indent=2,allow_nan=False))
    np.savez(DATA/f"{task}_outputs.npz",rows=test,probas=all_p[len(valid):],reg=pr[len(valid):,3])
    print("Frozen",task,best["model"],best["buy_weight"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--task",choices=["matched","minute","both"],default="both")
    task=parser.parse_args().task
    for item in (["matched","minute"] if task=="both" else [task]):
        train_model(item)
