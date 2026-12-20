"""Frozen prior model replay for the very same previously unseen symbol/times."""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
from safetensors.torch import load_file
from package.forward_net import NETWORKS
from .forward_deep import DEVICE, predict
from .forward_data import WEIGHTS, OUT as PRIOR
from .forward_select import combinations, fingerprints
from .global_prices import RUN as BASE
from .global_regime import OUT
from .v2_evaluate import metrics


def main():
    torch.set_num_threads(3)
    policy=json.loads((PRIOR/"policy.json").read_text())
    if policy["sha256"]!=fingerprints():
        raise ValueError("Old model changed")
    scores={}
    for part in ("paired","fresh"):
        x=np.load(BASE/f"{part}.npy")
        bars=pd.read_csv(BASE/f"{part}_predictions.csv.gz")
        data=np.load(BASE/f"{part}_sequence.npz")
        seq=torch.tensor(data["seq"],device=DEVICE)
        idx=torch.tensor(data["idx"],dtype=torch.long,device=DEVICE)
        p={}
        for name in ["full","extended"]:
            p[name]=lgb.Booster(model_file=str(WEIGHTS/f"{name}.txt")).predict(x,num_threads=3)
        for name,cls in NETWORKS.items():
            net=cls()
            net.load_state_dict(load_file(str(WEIGHTS/f"{name}.safetensors")))
            p[name]=predict(net.to(DEVICE),seq,idx)
        probs=combinations(p)
        results={}
        for key,rule in policy["choices"].items():
            pred=(probs[rule["name"]]*rule["weights"]).argmax(1)
            ii=np.ones(len(x),bool) if part=="paired" else ~bars.seen.to_numpy()
            expected=bars["accuracy" if key=="accuracy" else "buy"].to_numpy()
            y=bars.actual.to_numpy()
            results[key]=dict(previous=metrics(y[ii],pred[ii]),current=metrics(y[ii],expected[ii]),
                gained=int(np.sum(ii & (pred!=y) & (expected==y))),
                lost=int(np.sum(ii & (pred==y) & (expected!=y))))
            print(part,key,results[key]["previous"]["accuracy"],results[key]["current"]["accuracy"],flush=True)
        scores[part]=results
    (OUT/"reference.json").write_text(json.dumps(scores,indent=2))


if __name__=="__main__":
    main()
