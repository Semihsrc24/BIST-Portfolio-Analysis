"""Lock two decisions without touching forward labels."""
import json
import hashlib
import numpy as np
import pandas as pd
from .global_prices import RUN as BASE
from .global_regime import OUT, WEIGHTS
from .v2_evaluate import metrics


def decision(cat, net, row):
    p=cat*row["cat"] + net*(1.-row["cat"])
    if not np.isfinite(p).all() or not np.allclose(p.sum(1),1.,atol=1e-5):
        raise ValueError("Invalid probabilities")
    return p,(p*row["weights"]).argmax(1)


def select(y, cat, net):
    trials=[]
    for share in (.25,.5,.75):
        for sell in (.85,1.,1.10):
            for buy in (.95,1.,1.1,1.2,1.3,1.4,1.5):
                row=dict(cat=share,weights=[sell,1.,buy])
                p,pred=decision(cat,net,row)
                m=metrics(y,pred)
                a=m["classes"]["AL"]
                ok=min(c["recall"] for c in m["classes"].values())>=.20 and a["recall"]>=.60
                score=.40*m["accuracy"]+.20*m["macro_f1"]+.40*a["f1"]
                trials.append(dict(**row,validation=m,eligible=ok,score=score))
    return dict(accuracy=max(trials,key=lambda r:r["validation"]["accuracy"]),
                buy=max((r for r in trials if r["eligible"]),key=lambda r:r["score"]))


def digests():
    files=[WEIGHTS/name for name in ("cat.cbm","net.safetensors","norm.npz","daily.txt")]
    files.extend([OUT/"columns.json",BASE/"news.csv.gz"])
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


if __name__=="__main__":
    bars=pd.read_csv(BASE/"study.csv.gz",parse_dates=["time"])
    y=bars.loc[bars.time>="2026-12-02","actual"].to_numpy()
    if bars.time.max()>=pd.Timestamp("2026-12-16"):
        raise ValueError("Unexpected tail")
    policies=select(y,np.load(BASE/"cat.npy"),np.load(BASE/"net.npy"))
    report=dict(choices=policies,hashes=digests(),train=683317,validation=len(y),valid_to="2026-12-15")
    (OUT/"policy.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    for name,row in policies.items():
        print(name,row["cat"],row["weights"],row["validation"]["accuracy"],row["validation"]["classes"]["AL"])
