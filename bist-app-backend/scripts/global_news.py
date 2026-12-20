"""Turkey-linked macro news and BIST companies. Keep the unrestricted archive separate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree
import json
import re
import time
import pandas as pd
import requests
from package.headlines import ALIASES, symbols_in, normalize
from package.hybrid import NewsModel
from package.v2 import MODEL, DATA
from .global_prices import BASE, RUN
from .download_checks import events
from package.symbols import ISTANBUL

THEMES = {
    "rates": 'Fed Türkiye OR Fed "dolar/TL" OR Fed BIST OR ECB Türkiye',
    "energy": 'Türkiye petrol OR Türkiye doğalgaz OR "BOTAŞ" OR "TÜPRAŞ" petrol',
    "trade": 'Türkiye ihracat OR Türkiye ithalat OR Türkiye gümrük OR Türkiye tarife',
    "risk": 'Türkiye CDS OR Türkiye "kredi notu" OR Türkiye yaptırım OR BIST "yabancı yatırımcı"',
    "local": '"TCMB" OR "Borsa İstanbul" OR "dolar/TL" OR "Türkiye enflasyonu"',
}
LINK = re.compile(r"\b(turkiye\w*|turk (?:lirasi\w*|ekonomi\w*|ihracat\w*|sirket\w*|banka\w*)|"
                  r"tcmb|bist(?:30|100)?|xu100|borsa istanbul|dolar tl|euro tl|usdtry|eurtry|botas|tupras)\b")
CHANNELS = {
    "energy": r"petrol\w*|brent|dogal ?gaz\w*|lng|opec|enerji ithalat\w*|boru hatt\w*",
    "trade": r"ihrac\w*|ithal\w*|gumruk\w*|tarife\w*|dis ticaret\w*|kota\w*",
    "risk": r"yaptirim\w*|cds|risk primi\w*|kredi not\w*|fitch|moody\w*|yabanci yatirim\w*|ambargo\w*",
    "rates": r"fed|ecb|avrupa merkez bankasi|abd enflasyon\w*|abd tahvil\w*",
    "local": r"tcmb|bist(?:30|100)?|borsa istanbul|xu100|dolar tl|euro tl|usdtry|eurtry|"
             r"enflasyon\w*|politika faiz\w*|turk lirasi\w*|cari acik\w*|cari denge\w*",
}


def turkey_theme(title):
    """RSS language and country are search settings, not evidence of relevance."""
    text = normalize(title)
    if not LINK.search(text):
        return None
    for name, pattern in CHANNELS.items():
        if re.search(r"\b(?:"+pattern+r")\b", text):
            return name
    return None


def download(job):
    key,query,mode = job
    time.sleep(1.1)
    try:
        response=requests.get("https://news.google.com/rss/search",
            params=dict(q=query,hl="tr",gl="TR",ceid="TR:tr"),timeout=14)
        if response.status_code==429:
            time.sleep(60)
        response.raise_for_status()
        rows=[]
        for item in ElementTree.fromstring(response.content).findall(".//item"):
            title=(item.findtext("title") or "").removesuffix(" - "+(item.findtext("source") or "")).strip()
            if not title or not item.findtext("pubDate"):
                continue
            if mode=="company":
                hits=set(symbols_in(title)) | (set(re.findall(r"\b[A-Z0-9]{4,6}\b",title)) & CODES)
                if len(hits)!=1 or not hits.issubset(set(key.split())):
                    continue
                symbol=hits.pop()
            else:
                symbol=key
            try:
                stamp=parsedate_to_datetime(item.findtext("pubDate")).isoformat()
            except (TypeError, ValueError, OverflowError):
                continue
            rows.append((mode,symbol,stamp,title))
        return rows,None
    except Exception as exc:
        return [],type(exc).__name__


CODES=set()
def main(reuse_companies=False):
    RUN.mkdir(exist_ok=True,parents=True)
    coverage=pd.read_csv(DATA/"coverage.csv")
    CODES.update(coverage.loc[~coverage.retired,"symbol"])
    jobs=[]
    periods=pd.date_range("2026-09-10","2026-12-24",freq="7D")
    for start,end in zip(periods,periods[1:]):
        for key,terms in THEMES.items():
            jobs.append((key,f"({terms}) after:{start.date()} before:{end.date()}","turkey"))
    for code,names in (() if reuse_companies else ALIASES.items()):
        terms=" OR ".join(f'"{word}"' for word in (code,*names))
        for start,end in [("2026-09-12","2026-10-24"),("2026-10-24","2026-11-26"),("2026-11-26","2026-12-19")]:
            jobs.append((code,f"({terms}) after:{start} before:{end}","company"))
    other=[] if reuse_companies else sorted(CODES-set(ALIASES))
    for i in range(0,len(other),6):
        batch=other[i:i+6]
        terms=" OR ".join(f'"{code}"' for code in batch)
        jobs.append((" ".join(batch),f"({terms}) hisse after:2026-09-12 before:2026-12-19","company"))
    rows,fail=[],[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(items,error) in enumerate(pool.map(download,jobs)):
            rows.extend(items)
            if error:
                fail.append((jobs[i][0],error))
            if i%25==0:
                print(i,len(rows),len(fail),flush=True)
    df=pd.DataFrame(rows,columns=["mode","key","time","title"])
    if df.empty:
        raise ValueError("No headlines returned")
    df["time"]=pd.to_datetime(df.time,utc=True).dt.tz_convert("Europe/Istanbul").dt.tz_localize(None)
    df=df[df.time.between("2026-09-10","2026-12-18 15:15")].copy()
    macro = df["mode"].eq("turkey")
    df.loc[macro,"key"] = df.loc[macro,"title"].map(turkey_theme)
    rejected = int(df.key.isna().sum())
    df = df.dropna(subset=["key"]).copy()
    if not df["mode"].eq("turkey").any():
        raise ValueError("No verified Turkey-related news")
    before=len(df)
    df["hash"]=pd.util.hash_pandas_object(df.title.map(normalize),index=False).astype(str)
    df=df.sort_values("time").drop_duplicates(["mode","key","hash"])
    scores=NewsModel.load(MODEL/"news.json.gz").predict(df.title)
    df["score"]=scores[:,2]-scores[:,0]
    duplicates=before-len(df)
    df=df.drop(columns="title")
    if reuse_companies:
        old = pd.read_csv(BASE/"news.csv.gz",parse_dates=["time"],dtype={"hash":str})
        df = pd.concat([df,old[old["mode"]=="company"]],ignore_index=True)
    for mode, part in df.groupby("mode"):
        events("tr_macro" if mode=="turkey" else "tr_company", part, part.time.dt.tz_localize(ISTANBUL),
               numeric=["score"], keys=["mode","key","hash"])
    df.to_csv(RUN/"news.csv.gz",index=False)
    audit=dict(queries=len(jobs),failures=fail,duplicates=duplicates, excluded_unlinked=rejected,
               company_archive=reuse_companies, retrieved_at=pd.Timestamp.now(tz=ISTANBUL).isoformat(),
               companies=df[df["mode"]=="company"].key.nunique(),counts=df.groupby("mode").size().to_dict(),
               themes=df[df["mode"]=="turkey"].groupby("key").size().to_dict())
    (RUN/"news.json").write_text(json.dumps(audit,indent=2))
    print(audit["counts"],audit["companies"],len(fail),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-companies", action="store_true")
    main(parser.parse_args().reuse_companies)
