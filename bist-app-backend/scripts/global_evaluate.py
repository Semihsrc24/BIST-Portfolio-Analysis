"""Evaluate frozen decisions and mask information sources without refitting."""
import json
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from safetensors.torch import load_file
from .global_regime import WEIGHTS, OUT
from .global_prices import RUN as BASE
from .global_neural import MacroNetwork, inputs, predict, DEVICE
from .global_select import digests, decision
from .forward_data import CACHE, later_signals
from .forward_score import backtest
from .v2_evaluate import metrics


def calculate(frame, probs, rules, original, all_rows):
    y=frame.actual.to_numpy()
    report=dict(rows=len(frame),symbols=frame.symbol.nunique(),scores={},costs={},sensitivity={})
    for key, p in probs.items():
        if key!="full":
            continue
        for i,label in enumerate(["cat","net"]):
            report["scores"][label]=metrics(y,p[i][all_rows].argmax(1))
        for name,row in rules.items():
            values,pred=decision(p[0][all_rows],p[1][all_rows],row)
            report["scores"][name]=metrics(y,pred)
            report["costs"][name]=[backtest(frame,pred,631,bps) for bps in (0,5,10)]
            report["sensitivity"][name]={}
            for group,(a,b) in probs.items():
                if group=="full":
                    continue
                masked,sig=decision(a[all_rows],b[all_rows],row)
                m=metrics(y,sig)
                report["sensitivity"][name][group]=dict(changed=int((sig!=pred).sum()),
                    accuracy=m["accuracy"],buy_f1=m["classes"]["AL"]["f1"],
                    mean_buy_delta=float(np.abs(values[:,2]-masked[:,2]).mean()))
    if original is not None:
        for name in ("accuracy","balanced","tech"):
            report["scores"]["previous_"+name]=metrics(y,original[name].to_numpy()[all_rows])
    return report


def evaluate(part,policy,cat,net,center,scale):
    x=np.load(BASE/(part+"_global.npy"))
    bars=pd.read_csv(BASE/(part+".csv.gz"),parse_dates=["time"])
    if not (bars.time>pd.Timestamp("2026-12-15 23:59:59")).all():
        raise ValueError("Invalid cutoff")
    cols=json.loads((OUT/"columns.json").read_text())
    masks={"full":[],"company":[i for i,k in enumerate(cols) if k in ("tone","trend_sentiment","move_sentiment")
            or k.startswith(("firm_s","firm_n"))],
            "world":[i for i,k in enumerate(cols) if k.endswith(("_tone","_count"))],
            "oil_gold":[i for i,k in enumerate(cols) if k.startswith(("brent","wti","gold"))],
            "regime":[i for i,k in enumerate(cols) if k in ("daily_up","up_streak","trend_sentiment","breadth20","from_peak")
                      or k.startswith("trend")]}
    probs={}
    for name,mask in masks.items():
        z=x.copy()
        z[:,mask]=np.nan
        probs[name]=(cat.predict_proba(z,thread_count=3),
                     predict(net,inputs(part,z,center,scale),np.arange(len(z))))
    original=None
    if part=="paired":
        original=pd.read_csv(CACHE/"forward_rss.csv.gz",parse_dates=["time"])
        pd.testing.assert_frame_equal(bars[["symbol","time","actual"]],original[["symbol","time","actual"]])
    rows=np.arange(len(bars))
    result=calculate(bars,probs,policy,original,rows)
    for name,row in policy.items():
        p,pred=decision(*probs["full"],row)
        bars[name]=pred
        bars[[name+"_"+s for s in ("sell","hold","buy")]]=p
    if part=="fresh":
        seen=pd.read_csv(CACHE/"partial.csv.gz",parse_dates=["time"])
        old=bars[["symbol","time"]].merge(seen[["symbol","time"]],how="left",indicator=True,
                                          validate="one_to_one")._merge.eq("both").to_numpy()
        result["previously_seen"]=int(old.sum())
        result["unseen"]=calculate(bars.loc[~old],probs,policy,None,rows[~old])
        later = later_signals(bars, seen)
        result["later_signals"] = (calculate(bars.loc[later], probs, policy, None, rows[later])
                                   if later.any() else None)
        result["overlapping_unseen"] = int((~old & ~later).sum())
        bars["seen"]=old
    bars.to_csv(BASE/(part+"_predictions.csv.gz"),index=False)
    (OUT/(part+".json")).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(part,result["rows"],result["scores"]["accuracy"]["accuracy"],
          result["scores"]["buy"]["classes"]["AL"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    policy=json.loads((OUT/"policy.json").read_text())
    if policy["hashes"]!=digests():
        raise ValueError("Artifacts changed")
    cat=CatBoostClassifier()
    cat.load_model(str(WEIGHTS/"cat.cbm"))
    stats=np.load(WEIGHTS/"norm.npz")
    net=MacroNetwork(len(stats["center"]))
    net.load_state_dict(load_file(str(WEIGHTS/"net.safetensors")))
    net.to(DEVICE).eval()
    for key in ("paired","fresh"):
        evaluate(key,policy["choices"],cat,net,stats["center"],stats["scale"])
