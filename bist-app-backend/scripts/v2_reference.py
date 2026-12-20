"""Rebuild the web disclosure tables from KAP source documents. No price targets."""
import gzip
import json
from pathlib import Path
import argparse
import pandas as pd
from package.hybrid import NewsModel
from package.v2 import DATA, MODEL
from .parse_kap import ratios, parse
from .download_checks import disclosures


def rebuild(source):
    raw = pd.read_csv(source / "announcements.csv.gz")
    if raw.duplicated(["symbol","id"]).any():
        raise ValueError("Conflicting notice key")
    reports = raw[(raw.kind=="FR") & (raw.title=="Finansal Rapor")]
    rows = []
    for entry in reports.itertuples():
        doc = source / f"{entry.id}.html.gz"
        rows.append(parse(gzip.decompress(doc.read_bytes()).decode(),entry))
    events = raw[raw.kind=="ODA"].copy()
    title = events.summary.fillna("").str.strip().replace("", None).fillna(events.title)
    pred = NewsModel.load(MODEL/"news.json.gz").predict(title)
    events["tone"] = pred[:,2] - pred[:,0]
    output = DATA / "kap"
    output.mkdir(exist_ok=True,parents=True)
    statements = ratios(pd.DataFrame.from_records(rows))
    disclosures(statements, events)
    statements.to_csv(output / "statements.csv",index=False)
    events[["symbol","published","id","title","tone"]].to_csv(output / "events.csv.gz",index=False)
    result = dict(reports=len(rows),announcements=len(events),companies=events.symbol.nunique(),
                  through=events.published.max(), price_training=False)
    Path("reports/v2_kap.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=DATA/"filings")
    rebuild(parser.parse_args().source)
