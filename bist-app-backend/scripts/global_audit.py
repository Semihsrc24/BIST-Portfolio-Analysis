"""Recompute the reported scores and measure publication coverage and trend slices."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from .global_prices import BASE as PRICES, RUN as BASE, SERIES
from .global_regime import OUT
from .forward_data import CACHE, DAILY


def verify(frame,key,expected):
    truth,pred=frame.actual.to_numpy(),frame[key].to_numpy()
    p,r,f,_=precision_recall_fscore_support(truth,pred,labels=[2],zero_division=0)
    al=expected["classes"]["AL"]
    np.testing.assert_allclose([accuracy_score(truth,pred),p[0],r[0],f[0]],
        [expected["accuracy"],al["precision"],al["recall"],al["f1"]])
    if len(frame)!=expected["rows"]:
        raise ValueError("Incomplete score file")


def run():
    micro=json.loads((OUT/"micro.json").read_text())
    names=json.loads((OUT/"columns.json").read_text())
    records={}
    for part in ["paired","fresh"]:
        raw=json.loads((OUT/f"{part}.json").read_text())
        df=pd.read_csv(BASE/f"{part}_micro.csv.gz",parse_dates=["time"])
        assert not df.duplicated(["symbol","time"]).any()
        if part=="fresh":
            assert (df.time+pd.Timedelta(minutes=10)<=pd.Timestamp("2026-12-18 15:15")).all()
        for key in ("accuracy","buy"):
            verify(df,key,raw["scores"][key])
            verify(df,"micro_"+key,micro[part][key])
            if part=="fresh":
                verify(df.loc[~df.seen],key,raw["unseen"]["scores"][key])
                verify(df.loc[~df.seen],"micro_"+key,micro["unseen"][key])
        x=np.load(BASE/f"{part}_global.npy")
        df["trend"]=pd.cut(x[:,names.index("trend20")],[-np.inf,-.05,.05,np.inf],
                           labels=["down","flat","up"])
        score=x[:,names.index("firm_s72")]
        df["tone"]=np.select([np.isnan(score),score<-.15,score>.15],
                              ["missing","negative","positive"],default="neutral")
        stats=[]
        for (trend,tone),g in df.groupby(["trend","tone"],observed=True):
            stats.append(dict(trend=trend,tone=tone,rows=len(g),actual_up=float((g.actual==2).mean()),
                              accuracy=float((g.accuracy==g.actual).mean())))
        records[part]=stats
    news=pd.read_csv(BASE/"news.csv.gz",dtype={"hash":str})
    previous=set()
    for path in [DAILY/"rss.csv.gz",CACHE/"fresh.csv.gz"]:
        df=pd.read_csv(path,dtype={"key":str})
        previous.update(zip(df.symbol,df.key))
    n=news[news["mode"]=="company"]
    summary=json.loads((BASE/"news.json").read_text())
    summary["additional_pairs"]=len(set(zip(n.key,n["hash"]))-previous)
    summary["distinct_hashes"]=news["hash"].nunique()
    sizes={p.name:len(pd.read_csv(p)) for p in (PRICES/"hour").glob("*.csv.gz")
           if p.name[0].isupper() or p.name.split(".")[0] in SERIES}
    summary["stock_hourly"]=sum(n for name,n in sizes.items() if name[0].isupper())
    summary["market_hourly"]=sum(sizes.values())-summary["stock_hourly"]
    summary["trend_groups"]=records
    (OUT/"audit.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary["additional_pairs"],"new company/headline pairs. All decisions verified.")


if __name__=="__main__":
    run()
