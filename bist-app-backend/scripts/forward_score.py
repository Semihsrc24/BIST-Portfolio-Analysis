"""One forward comparison using fixed weights, exact timestamps and unchanged labels."""
import json
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
import xgboost as xgb
from safetensors.torch import load_file
from package.forward_net import NETWORKS
from package.intraday import MODEL, STEPS
from package.v2_net import SequenceModel
from .forward_data import future, enrich, WEIGHTS, OUT, CACHE
from .forward_deep import predict
from .forward_select import combinations, fingerprints
from .intraday_train import DEVICE, windows
from .v2_evaluate import metrics


def backtest(frame, pred, universe, bps=5.):
    """Fixed equal notional per requested symbol. Unobserved intervals have no fill."""
    r = frame.exit.to_numpy() / frame.entry.to_numpy()
    side = pred == 2
    fee = bps / 10000
    pnl = np.where(side, r * (1-fee)/(1+fee) - 1, 0.)
    basket = pd.Series(pnl, index=frame.time).groupby(level=0).sum() / universe
    equity = np.r_[1., (1 + basket).cumprod()]
    days = (1 + basket).groupby(basket.index.date).prod() - 1
    return dict(trades=int(side.sum()), cost_bps_per_side=bps, net=float(equity[-1]-1),
                max_drawdown=float((equity/np.maximum.accumulate(equity)-1).min()),
                daily={str(k):float(v) for k,v in days.items()},
                daily_sharpe=float(days.mean()/days.std()) if len(days)>=20 and days.std()>0 else None)


def old_predictions(d, seq, ends):
    root = MODEL/"minute"
    meta = json.loads((root/"policy.json").read_text())
    cal = json.loads((root/"calibration.json").read_text())["selected"]["weights"]
    xgb_model = xgb.Booster()
    xgb_model.load_model(root/"xgb.ubj")
    px = xgb_model.inplace_predict(d["x"])
    pl = lgb.Booster(model_file=str(root/"lgb.txt")).predict(d["x"],num_threads=3)
    net = SequenceModel(len(STEPS))
    net.load_state_dict(load_file(str(root/"lstm.safetensors")))
    net.to(DEVICE).eval()
    with torch.no_grad():
        pr = torch.cat([net(windows(seq, batch))[:, :3].softmax(1).cpu()
                        for batch in ends.split(1024)]).numpy()
    p = (np.stack([px,pl,pr],axis=1)*np.array(meta["mix"])[None,:,None]).sum(1)
    return dict(previous=(p*[1,1,meta["buy_weight"]]).argmax(1),previous_buy=(p*cal).argmax(1))


def main(supplement=False):
    torch.set_num_threads(3)
    policy = json.loads((OUT/"policy.json").read_text())
    if fingerprints() != policy["sha256"]:
        raise ValueError("Model changed after selection")
    d = enrich(future(),supplement)
    frame = d["frame"].drop(columns=["row"])
    if frame.time.min() <= pd.Timestamp(policy["valid_to"])+pd.Timedelta(days=1)-pd.Timedelta(seconds=1):
        raise ValueError("Overlapping test")
    frame["entry"], frame["exit"] = d["entry"], d["exit"]
    frame["actual"] = d["y"]
    frame["signal_time"] = frame.time + pd.Timedelta(minutes=5)
    frame["outcome_time"] = frame.time + pd.Timedelta(minutes=10)
    seq = torch.tensor(d["seq"], device=DEVICE)
    ends = torch.tensor(d["idx"],dtype=torch.long,device=DEVICE)
    probs = {}
    for name in ("tech","full","extended"):
        booster = lgb.Booster(model_file=str(WEIGHTS/f"{name}.txt"))
        probs[name] = booster.predict(d["tech" if name=="tech" else "full"],num_threads=3)
    for name, cls in NETWORKS.items():
        net = cls()
        net.load_state_dict(load_file(str(WEIGHTS/f"{name}.safetensors")))
        probs[name] = predict(net.to(DEVICE),seq,ends)
    preds = old_predictions(d,seq,ends)
    preds["reverse"] = 1 - np.sign(d["x"][:,0]).astype(int)
    preds["always_buy"] = np.full(len(frame), 2)
    preds["always_sell"] = np.zeros(len(frame),int)
    preds["always_hold"] = np.ones(len(frame),int)
    choices = combinations(probs)
    for name,p in probs.items():
        preds[name] = p.argmax(1)
    for label,row in policy["choices"].items():
        p = choices[row["name"]]
        preds[label] = (p*row["weights"]).argmax(1)
        for i,side in enumerate(("sell","hold","buy")):
            frame[label+"_"+side] = p[:,i]
    report = dict(coverage=d["coverage"], symbols=frame.symbol.nunique(), market_symbols=len(d["codes"]),
                  missing=d["unavailable"],
                  rows=len(frame), scores={}, by_day={}, simulation={})
    groups = frame.groupby(frame.time.dt.date).indices
    if len(groups)!=2:
        raise ValueError("Both sessions required")
    for name,pred in preds.items():
        frame[name] = pred
        m = metrics(d["y"],pred)
        report["scores"][name] = m
        report["by_day"][name] = {str(k):metrics(d["y"][ii],pred[ii]) for k,ii in groups.items()}
        print(name, m["accuracy"], m["classes"]["AL"], flush=True)
        if name in ("previous","previous_buy","balanced","accuracy","reverse","always_buy"):
            report["simulation"][name] = [backtest(frame,pred,631,bps) for bps in (0,5,10)]
    # Feature masking measures the effect of the sentiment input with all weights fixed.
    present = np.isfinite(d["full"][:, -7])
    report["supplement"] = supplement
    report["news_effect"] = {}
    frame["news_present"] = present
    masked = d["full"].copy()
    masked[:, -7] = np.nan
    without = dict(probs)
    for name in ("full","extended"):
        tree = lgb.Booster(model_file=str(WEIGHTS/f"{name}.txt"))
        without[name] = tree.predict(masked,num_threads=3)
    for label,row in policy["choices"].items():
        p = combinations(without)[row["name"]]
        no_news = (p*row["weights"]).argmax(1)
        delta = np.abs(p[:,2]-choices[row["name"]][:,2])
        report["news_effect"][label] = dict(
            changed_scores=int((delta>1e-9).sum()),changed_labels=int((no_news!=preds[label]).sum()),
            without=metrics(d["y"],no_news),
            news_subset=metrics(d["y"][present],preds[label][present]) if present.any() else None)
    suffix = "_rss" if supplement else ""
    frame.to_csv(CACHE/("forward"+suffix+".csv.gz"),index=False)
    (OUT/("test"+suffix+".json")).write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--supplement",action="store_true")
    main(parser.parse_args().supplement)
