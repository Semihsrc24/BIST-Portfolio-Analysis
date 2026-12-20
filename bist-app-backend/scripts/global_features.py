"""Time-safe joins for company, macroeconomic and geopolitical features."""
import argparse
import json
import numpy as np
import pandas as pd
from .global_prices import BASE, SERIES, RUN
from .global_news import THEMES
from .global_regime import OUT
from .forward_data import DAILY, CACHE


def rolling_tone(times, news, hours):
    """Use [t-hours, t) only. Never forward fill a rolling statistic."""
    right = news.sort_values("time")
    t = np.asarray(times,dtype="datetime64[ns]")
    stamps = right.time.to_numpy(dtype="datetime64[ns]")
    scores = right.score.to_numpy(float)
    start = stamps.searchsorted(t-np.timedelta64(hours,"h"))
    end = stamps.searchsorted(t)
    count = end-start
    total = np.r_[0.,scores.cumsum()]
    mean = (total[end]-total[start])/np.maximum(1,count)
    return np.column_stack([np.log1p(count),np.where(count>0,mean,np.nan)])


def company_events(news):
    frames=[]
    for source in (DAILY/"rss.csv.gz", CACHE/"fresh.csv.gz"):
        d = pd.read_csv(source,dtype={"key":str})
        frames.append(pd.DataFrame(dict(time=pd.to_datetime(d.published_at,utc=True).dt.tz_convert(
            "Europe/Istanbul").dt.tz_localize(None),key=d.symbol,score=d.pos-d.neg,hash=d.key)))
    company=pd.concat([*frames,news[news["mode"]=="company"]],ignore_index=True)
    company=company.sort_values("time").drop_duplicates(["key","hash"])
    return {s+".IS":g for s,g in company.groupby("key")}


def hour_data(key):
    s=pd.read_csv(BASE/"hour"/(key+".csv.gz"),parse_dates=["time"]).set_index("time").Close
    s=s[np.isfinite(s)&(s>0)].sort_index()
    if s.index.has_duplicates:
        raise ValueError(key)
    # Vendor hourly timestamps mark interval start. Delay by another 15 min.
    s.index=s.index.tz_convert("Europe/Istanbul").tz_localize(None)+pd.Timedelta(minutes=75)
    return pd.DataFrame({key+"_h"+str(k):s.pct_change(k,fill_method=None) for k in (1,6,24)})


def regime_at(bars, regimes):
    left = bars[["symbol","time","row"]].sort_values("time")
    right = regimes.copy()
    right["time"] = right.date+pd.Timedelta(days=1)
    joined = pd.merge_asof(left,right.sort_values("time"),by="symbol",on="time",direction="backward",
                           tolerance=pd.Timedelta(days=8)).sort_values("row")
    if not (joined.date.isna() | (joined.date<joined.time.dt.normalize())).all():
        raise ValueError("Future daily close")
    return joined.drop(columns=["time","date","row","symbol"]).reset_index(drop=True)


def build(part):
    bars=pd.read_csv(RUN/(part+".csv.gz"),parse_dates=["time"])
    if not np.array_equal(bars.row,np.arange(len(bars))):
        raise ValueError("Unexpected alignment")
    full=np.load(RUN/(part+".npy"),mmap_mode="r")
    news=pd.read_csv(RUN/"news.csv.gz",parse_dates=["time"],dtype={"hash":str})
    company=company_events(news)
    regimes=pd.read_csv(RUN/"regimes.csv.gz",parse_dates=["date"])
    reg=regime_at(bars,regimes)
    times=pd.DatetimeIndex(sorted(bars.time.unique()))
    world={}
    macro = news[news["mode"]=="turkey"]
    if macro.empty or not macro.key.isin(THEMES).all() or not news["mode"].isin(["company","turkey"]).all():
        raise ValueError("Expected Turkey-filtered news archive")
    for name in THEMES:
        g = macro[macro.key==name]
        for hours in (6,48):
            a=rolling_tone(times,g,hours)
            world[f"tr_{name}_{hours}_count"]=a[:,0]
            world[f"tr_{name}_{hours}_tone"]=a[:,1]
    hourly=pd.concat([hour_data(key).reindex(times,method="ffill",tolerance=pd.Timedelta(days=4))
                      for key in SERIES],axis=1)
    by_time=pd.concat([hourly,pd.DataFrame(world,index=times)],axis=1)
    company_values=np.full((len(bars),7),np.nan,np.float32)
    company_values[:,[0,2]]=0.
    for code,idx in bars.groupby("symbol").indices.items():
        stamps=bars.time.iloc[idx]
        if code in company:
            for j,hours in enumerate((12,72)):
                company_values[idx,2*j:2*j+2]=rolling_tone(stamps,company[code],hours)
        path=BASE/"hour"/(code.removesuffix(".IS")+".csv.gz")
        if path.exists():
            company_values[idx,4:]=hour_data(code.removesuffix(".IS")).reindex(
                stamps,method="ffill",tolerance=pd.Timedelta(days=4)).to_numpy()
    local=pd.DataFrame(company_values,columns=["firm_n12","firm_s12","firm_n72","firm_s72",
                                              "firm_h1","firm_h6","firm_h24"])
    group = by_time.reindex(bars.time).reset_index(drop=True).astype(np.float32)
    # Couple regime and asset-specific sensitivity with newly visible information.
    for name in SERIES:
        group[name+"_shock"]=group[name+"_h6"]*reg[name+"_sensitivity"]
    local["trend_sentiment"]=local.firm_s72*reg.trend20
    local["move_sentiment"]=local.firm_s12*full[:,0]
    reg=reg.astype(np.float32)
    blocks=[full,reg.to_numpy(),local.to_numpy(),group.to_numpy()]
    cols=[f"tech_{i}" for i in range(55)]+["tone","kap","equity","current","margin","profit","sales"]
    cols+=list(reg.columns)+list(local.columns)+list(group.columns)
    x=np.column_stack(blocks).astype(np.float32,copy=False)
    if np.isinf(x).any() or len(cols)!=len(set(cols)) or x.shape!=(len(bars),len(cols)):
        raise ValueError("Bad model features")
    info=dict(rows=len(bars),symbols=bars.symbol.nunique(),features=len(cols),
              company=int(np.isfinite(local.firm_s72).sum()), world=int(group.filter(like="_tone").notna().any(axis=1).sum()),
              daily=int(reg.daily_up.notna().sum()),hourly_stock=int(local.firm_h1.notna().sum()))
    if part=="study":
        (OUT/"columns.json").write_text(json.dumps(cols,indent=2))
    elif cols!=json.loads((OUT/"columns.json").read_text()):
        raise ValueError("Mismatched inputs")
    (OUT/(part+"_coverage.json")).write_text(json.dumps(info,indent=2))
    np.save(RUN/(part+"_global.npy"),x)
    print(part,info,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("parts",nargs="+",choices=["study","paired","fresh"])
    for part in parser.parse_args().parts:
        build(part)
