"""Extract the first ('current period') amounts from each original KAP XBRL rendering."""
import gzip
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .collect_kap import CACHE
from .download_checks import disclosures

TAGS = {
    "Assets": "assets", "Equity": "equity", "EquityAndLiabilities": "balance",
    "CurrentAssets": "current_assets", "CurrentLiabilities": "current_liabilities",
    "Liabilities": "liabilities", "CashAndCashEquivalents": "cash",
    "Revenue": "revenue", "GrossProfit": "gross_profit", "ProfitLoss": "profit"
}
UNITS = {"TL": 1, "1000TL": 1000, "1000000TL": 1000000}
FIELD = re.compile(r'taxonomy-field-name">ifrs-full_(' + "|".join(TAGS) + r')\|')
CELL = re.compile(r'<td class="taxonomy-context-value[^"]*">(.*?)</td>', re.S)


def numbers(block):
    values = []
    for cell in CELL.findall(block):
        hit = re.search(r'\btitle="(-?\d+(?:\.\d+)?)"', cell)
        values.append(float(hit[1]) if hit else None)
    return values


def parse(doc, item):
    text = doc.replace(r"\u003c", "<").replace(r"\u003e", ">").replace(r'\"', '"')
    info = re.search(r'"ftNiteligi":"(\w+)","decimalDegree":"(\w+)"', text)
    stamp = re.search(r'"publishDate":"([^"]+)","disclosureId":"[^"]+","disclosureIndex":(\d+)', text)
    if not info or not stamp or int(stamp[2]) != item.id:
        raise ValueError("unknown format")
    date = pd.to_datetime(stamp[1], format="%Y.%m.%d %H:%M:%S")
    if date != pd.Timestamp(item.published):
        raise ValueError("date mismatch")
    if info[2] not in UNITS:
        raise ValueError("unsupported currency")
    record = dict(symbol=item.symbol, published=date, id=item.id, year=int(item.year),
                  quarter=int(item.period), consolidated=info[1] == "CS", unit=info[2])
    for match in FIELD.finditer(text):
        key = TAGS[match[1]]
        if key in record:
            continue
        chunk = text[match.end():match.end()+6500].split("taxonomy-field-name", 1)[0]
        values = numbers(chunk)
        if not values:
            continue
        # Banks render TRY, FX, total for each balance-sheet period.
        balance_sheet = key not in ("revenue", "gross_profit", "profit")
        if balance_sheet and len(values) == 6:
            values = [values[2], values[5]]
        if len(values) not in (2, 3, 4):
            continue
        record[key] = values[0]
        if key in ("assets", "revenue", "profit"):
            record["previous_" + key] = values[1]
    if not record.get("assets") or record["assets"] <= 0 or record.get("equity") is None:
        raise ValueError("balance unavailable")
    gross = record["assets"]
    if not record.get("balance") or abs(record["balance"] - gross) > max(2, .0001 * gross):
        raise ValueError("balance mismatch")
    if record.get("liabilities") is not None:
        if abs(gross - record["equity"] - record["liabilities"]) > max(2, .0001 * gross):
            raise ValueError("equity mismatch")
    record["liabilities"] = gross - record["equity"]
    return record


def ratios(df):
    def div(num, denom):
        return num / denom.where(denom > 0)

    for col in ("current_assets", "current_liabilities", "cash", "revenue", "previous_revenue",
                "profit", "previous_profit", "gross_profit", "previous_assets"):
        if col not in df:
            df[col] = np.nan
    df["equity_ratio"] = div(df.equity, df.assets)
    df["liability_equity"] = div(df.liabilities, df.equity)
    df["current_ratio"] = div(df.current_assets, df.current_liabilities)
    df["cash_ratio"] = div(df.cash, df.current_liabilities)
    df["net_margin"] = div(df.profit, df.revenue)
    df["gross_margin"] = div(df.gross_profit, df.revenue)
    df["sales_growth"] = div(df.revenue, df.previous_revenue) - 1
    df["profit_change_assets"] = div(df.profit - df.previous_profit, df.assets)
    df["profit_assets"] = div(df.profit, df.assets)
    df["asset_growth"] = div(df.assets, df.previous_assets) - 1
    return df


def run():
    announcements = pd.read_csv(CACHE / "announcements.csv.gz")
    if announcements.duplicated(["symbol", "id"]).any():
        raise ValueError("Duplicate disclosure key")
    reports = announcements[(announcements.kind == "FR") & (announcements.title == "Finansal Rapor")]
    records, rejected = [], {}
    for item in reports.itertuples():
        path = CACHE / f"{item.id}.html.gz"
        if not path.exists():
            continue
        try:
            records.append(parse(gzip.decompress(path.read_bytes()).decode(), item))
        except ValueError as exc:
            rejected[str(item.id)] = str(exc)
    if not records:
        raise ValueError("No usable financial reports")
    statements = ratios(pd.DataFrame.from_records(records))
    events = announcements[announcements.kind == "ODA"].merge(
        pd.read_csv(CACHE / "tone.csv"), on=["id", "symbol"], how="left", validate="one_to_one")
    if events.tone.isna().any():
        raise ValueError("Update scores with scripts.kap_sentiment")
    if not np.isfinite(events.tone).all() or (events.tone.abs() > 1).any():
        raise ValueError("Invalid sentiment score")
    disclosures(statements, events)
    statements.to_csv(CACHE / "statements.csv", index=False)
    events[["symbol", "published", "id", "title", "tone"]].to_csv(CACHE / "events.csv.gz", index=False)
    latest = (statements.sort_values(["year", "quarter", "consolidated", "published", "id"])
              .groupby("symbol").tail(1))
    periods = (latest.year.astype(str) + "Q" + latest.quarter.astype(str)).value_counts().to_dict()
    audit = dict(last_quarters=periods, unique_ids=int(announcements.id.nunique()),
                 duplicate_keys=int(announcements.duplicated(["symbol", "id"]).sum()),
                 announcements=len(announcements), events=len(events), event_stocks=events.symbol.nunique(),
                 event_start=events.published.min(), event_end=events.published.max(),
                 requested=len(reports), parsed=len(records), stocks=statements.symbol.nunique(),
                 missing_files=len(reports) - len(records) - len(rejected), rejected=rejected,
                 units=statements.unit.value_counts().to_dict(),
                 ratio_counts=statements[["equity_ratio", "current_ratio", "net_margin",
                                        "profit_assets", "sales_growth"]].count().to_dict())
    Path("reports/kap_data.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)


if __name__ == "__main__":
    run()
