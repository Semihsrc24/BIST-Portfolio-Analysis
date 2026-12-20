"""Score chronological holdouts. Daily comparison uses identical frozen symbol/date keys."""
import hashlib
import json
import numpy as np
import pandas as pd
from package.intraday import DATA, MODEL, REPORT
from package.v2 import DATA as DAILY
from package.routers.market import BIST30_SYMBOLS
from .v2_evaluate import metrics, close_metrics
from .v2_trees import day


def read(task,key):
    return np.load(DATA/"matrix"/f"{task}_{key}.npy",mmap_mode="r",allow_pickle=False)


def compare(task):
    audit=json.loads((REPORT/"audit.json").read_text())
    if hashlib.sha256((DAILY/"predictions.csv.gz").read_bytes()).hexdigest()!=audit["daily_hash"]:
        raise ValueError("Daily predictions changed")
    policy=json.loads((MODEL/task/"policy.json").read_text())
    data=np.load(DATA/f"{task}_outputs.npz")
    rows,prob=data["rows"],data["probas"]
    expected=np.flatnonzero(read(task,"date")>=day("2026-11-23"))
    if not np.array_equal(expected,rows):
        raise ValueError("Missing or extra forecasts")
    def values(key):
        return read(task,key)[rows]
    symbols=np.array(json.loads((DATA/"matrix/codes.json").read_text()))[values("code")]
    dates=values("date").astype("datetime64[D]")
    y=values("y")
    p=(prob*np.array(policy["mix"])[None,:,None]).sum(1)
    pred=(p*[1.,1.,policy["buy_weight"]]).argmax(1)
    info=dict(policy=policy,stocks=len(np.unique(symbols)),observations=len(rows),
              selected=metrics(y,pred), alternatives={}, baselines={},subsets={})
    for col,name in enumerate(("xgb","lgb","lstm")):
        info["alternatives"][name]=metrics(y,prob[:,col].argmax(1))
    for i,name in enumerate(("always_sell","always_hold","always_buy")):
        info["baselines"][name]=metrics(y,np.full(len(y),i))
    info["alternatives"]["unweighted"]=metrics(y,p.argmax(1))
    watch=np.isin(symbols,[s+".IS" for s in BIST30_SYMBOLS])
    five=np.isin(symbols,["THYAO.IS","AKBNK.IS","ASELS.IS","GARAN.IS","ARCLK.IS"])
    frame=pd.DataFrame(dict(symbol=symbols,date=dates,actual=y,predicted=pred,sell=p[:,0],hold=p[:,1],buy=p[:,2]))
    if task=="matched":
        daily=values("baseline")
        fusion=policy["fusion"]
        w=fusion["daily"]
        fused=values("prior").astype(float)*w+p*(1-w)
        hybrid=(fused*[1.,1.,fusion["buy_weight"]]).argmax(1)
        info["hybrid"]=metrics(y,hybrid)
        frame["hybrid"]=hybrid
        info["daily"]=metrics(y,daily)
        frame["daily"]=daily
        pool=pd.read_csv(DAILY/"predictions.csv.gz",parse_dates=["date"])
        eligible=pool[pool.date>=pd.Timestamp(policy["test"]["first"])]
        check=frame.merge(eligible[["symbol","date","actual","predicted"]],on=["symbol","date"],
                          suffixes=("","_v2"),how="left",validate="one_to_one")
        if not (check.actual==check.actual_v2).all() or not (check.daily==check.predicted_v2).all():
            raise ValueError("Paired forecast mismatch")
        info.update(daily_pool=len(eligible), excluded_unmatched=len(eligible)-len(rows))
    else:
        frame["bar_start"]=frame.date+pd.to_timedelta(values("slot").astype(int)*5+600,unit="min")
        frame["target_start"]=frame.bar_start+pd.Timedelta(minutes=5)
        frame["actual_return"]=values("change")
        frame["estimated_return"]=data["reg"]
        info["next_close"]={"lstm":close_metrics(values("price"),values("change"),data["reg"]),
                            "carry":close_metrics(values("price"),values("change"),0.)}
        last=values("x")[:,0]
        info["baselines"]["last_direction"]=metrics(y,np.sign(last).astype(int)+1)
        info["baselines"]["reversal"]=metrics(y,1-np.sign(last).astype(int))
    for name,mask in (("watchlist",watch),("five",five)):
        if mask.any():
            view=dict(selected=metrics(y[mask],pred[mask]),stocks=len(set(symbols[mask])))
            if task=="matched":
                view["daily"]=metrics(y[mask],daily[mask])
                view["hybrid"]=metrics(y[mask],hybrid[mask])
            info["subsets"][name]=view
    groups=[]
    for date,part in frame.groupby("date"):
        actual=part.actual.to_numpy()
        row=dict(date=str(date.date()),model=metrics(actual,part.predicted.to_numpy()))
        if task=="matched":
            row["daily"]=metrics(actual,part.daily.to_numpy())
            row["hybrid"]=metrics(actual,part.hybrid.to_numpy())
        groups.append(row)
    info["by_day"]=groups
    frame.to_csv(DATA/(task+"_predictions.csv.gz"),index=False,float_format="%.8g",compression={"method":"gzip","compresslevel":2})
    (REPORT/(task+".json")).write_text(json.dumps(info,indent=2,allow_nan=False))
    print(task,info["stocks"],info["selected"],info.get("daily",info.get("next_close")),flush=True)


if __name__=="__main__":
    compare("matched")
    compare("minute")
