"""Historical daily assistant model. Never fit on dates from the 5-minute study."""
import json
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from package.intraday import REPORT, MODEL
from package.v2 import DATA as DAILY
from package.adversarial import training_weights
from .global_prices import BASE, RUN, SERIES

OUT = REPORT.parent / "turkey"
WEIGHTS = MODEL.parent / "turkey"


def daily_macro(days):
    audit, factors = {}, {}
    for key in SERIES:
        s = pd.read_csv(BASE/"daily"/f"{key}.csv.gz",index_col="time",parse_dates=True).Close
        s = s.loc[np.isfinite(s) & (s>0)].sort_index()
        if s.index.has_duplicates:
            raise ValueError(key)
        audit[key] = dict(rows=len(s),first=str(s.index.min().date()),last=str(s.index.max().date()))
        # Never use another exchange's close stamped with the current session date.
        factors[key] = s.pct_change(fill_method=None).reindex(
            days-pd.Timedelta(days=1),method="ffill",tolerance=pd.Timedelta(days=5)).to_numpy()
    return pd.DataFrame(factors,index=days), audit


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    df = pd.read_csv(DAILY/"prices.csv.gz",usecols=["date","symbol","close","volume"],parse_dates=["date"])
    days = pd.DatetimeIndex(sorted(df.date.unique()))
    factors,audit = daily_macro(days)
    blocks = []
    for symbol,g in df.groupby("symbol"):
        g = g.set_index("date").sort_index()
        c = g.close
        r = c.pct_change(fill_method=None)
        x = pd.DataFrame(dict(r1=r, trend5=c.pct_change(5,fill_method=None),
                              trend20=c.pct_change(20,fill_method=None),trend60=c.pct_change(60,fill_method=None),
                              risk20=r.rolling(20).std(),breadth20=(r>0).rolling(20).mean(),
                              from_peak=c/c.rolling(60).max()-1,
                              activity=g.volume/g.volume.rolling(20).mean()))
        streak = (r>0).astype(int)
        x["up_streak"] = streak.groupby(streak.eq(0).cumsum()).cumsum()
        macro = factors.reindex(x.index)
        for name in SERIES:
            x[name+"_sensitivity"] = r.rolling(60,min_periods=40).corr(macro[name])
        x = x.join(macro)
        x["target"] = c.shift(-1)/c-1
        x["date"] = c.index
        x["end"] = x.date.shift(-1)
        x["symbol"] = symbol
        blocks.append(x.dropna(subset=["trend20"]))
    frame = pd.concat(blocks,ignore_index=True)
    cols = list(frame.columns[:-4])
    frame[cols] = frame[cols].replace([np.inf,-np.inf],np.nan).astype("float32")
    ordinals = pd.Series(np.arange(len(days)),index=days)
    train = (frame.end<"2026-09-01") & (frame.end.map(ordinals)-frame.date.map(ordinals)==1)
    model = LGBMClassifier(n_estimators=85,learning_rate=.06,num_leaves=15,min_child_samples=400,
                           reg_lambda=20,n_jobs=4,random_state=810,verbosity=-1,force_col_wise=True)
    weights = training_weights(frame[cols].to_numpy(),frame.date,cols,np.flatnonzero(train),"regime")
    model.fit(frame.loc[train,cols],(frame.target[train]>0).astype(int),sample_weight=weights)
    model.booster_.save_model(str(WEIGHTS/"daily.txt"))
    held = frame.loc[frame.date>="2026-09-01",["date","symbol",*cols]].copy()
    held["daily_up"] = model.predict_proba(held[cols])[:,1]
    held.to_csv(RUN/"regimes.csv.gz",index=False)
    info = dict(sources=audit,train=int(train.sum()),first=str(frame.date[train].min().date()),
                last_outcome=str(frame.end[train].max().date()),features=cols)
    (OUT/"regime.json").write_text(json.dumps(info,indent=2))
    print(info["train"],info["last_outcome"],len(held))


if __name__=="__main__":
    main()
