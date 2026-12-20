"""Evaluate the post-hoc challenger and a separate partial-session watchlist."""
import json
import lightgbm as lgb
import numpy as np
import pandas as pd
from safetensors.torch import load_file
from .forward_data import CACHE, WEIGHTS, OUT, enrich, future
from .forward_score import backtest
from .forward_tcn import ROOT, TemporalHybrid, tensors, DEVICE, predict, metrics


def score(partial):
    policy = json.loads((OUT/"tcn_policy.json").read_text())
    model = TemporalHybrid()
    model.load_state_dict(load_file(str(ROOT/"model.safetensors")))
    model.to(DEVICE).eval()
    d = enrich(future(partial),supplement=True)
    frame = d["frame"].copy()
    frame["entry"], frame["exit"], frame["actual"] = d["entry"],d["exit"],d["y"]
    if not partial:
        first = pd.read_csv(CACHE/"forward_rss.csv.gz",parse_dates=["time"])
        pd.testing.assert_frame_equal(frame[["symbol","time","actual"]],first[["symbol","time","actual"]],check_dtype=False)
    else:
        assert frame.time.max() <= pd.Timestamp("2026-12-18 14:50")
    seq, pos, context = tensors(d)
    rows = np.arange(len(frame))
    net = predict(model,(seq,pos,context),rows)
    missing = context.clone()
    missing[:,0] = float("nan")
    no_news = predict(model,(seq,pos,missing),rows)
    tree = lgb.Booster(model_file=str(WEIGHTS/"full.txt")).predict(d["full"],num_threads=3)
    results = dict(coverage=d["coverage"],symbols=frame.symbol.nunique(),market_symbols=len(d["codes"]),rows=len(frame),
                   scores={},simulation={},changed_scores=int((np.abs(net[:,2]-no_news[:,2])>1e-7).sum()))
    for key, row in {"direct":dict(share=1.,weights=[1,1,1]),**policy["choices"]}.items():
        p = net*row["share"]+tree*(1-row["share"])
        pred = (p*row["weights"]).argmax(1)
        frame[key]=pred
        m = metrics(d["y"],pred)
        results["scores"][key]=m
        results["simulation"][key]=backtest(frame,pred,30 if partial else 631,5.)
        print(partial,key,m["accuracy"],m["classes"]["AL"],flush=True)
    name = "partial" if partial else "tcn"
    (OUT/f"{name}.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    frame.to_csv(CACHE/f"{name}.csv.gz",index=False)


if __name__=="__main__":
    score(False)
    score(True)
