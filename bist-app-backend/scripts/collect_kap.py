"""Cache public company announcements and original financial statements from KAP."""
from datetime import datetime
import argparse
import gzip
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import re
import time

import pandas as pd
import requests

from package.sequence_data import DATA
from package.symbols import ISTANBUL
from .download_checks import events

KAP = "https://www.kap.org.tr/tr"
CACHE = DATA.parent / "v2/filings"
DECODER = json.JSONDecoder()


_next = 0.


def backoff(value, attempt):
    minimum = 90 * (attempt + 1)
    if not value:
        return minimum
    try:
        seconds = float(value) if value.isdigit() else parsedate_to_datetime(value).timestamp() - time.time()
        return max(minimum, seconds)
    except (TypeError, ValueError, OverflowError):
        return minimum


def get(path):
    global _next
    for attempt in range(4):
        try:
            time.sleep(max(0., _next - time.monotonic()))
            _next = time.monotonic() + 6.2
            r = requests.get(KAP + "/" + path, timeout=45)
            if r.status_code == 403:
                raise PermissionError("KAP denied access")
            if r.status_code == 429:
                delay = r.headers.get("Retry-After", "")
                seconds = backoff(delay, attempt)
                if attempt == 3:
                    raise PermissionError("KAP still rate-limited. Wait before using --resume.")
                print("KAP rate limit, waiting", seconds, flush=True)
                _next = max(_next, time.monotonic() + seconds)
                continue
            r.raise_for_status()
            return r.content.decode("utf-8")
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def members(html):
    text = html.replace('\\"', '"')
    pairs = re.findall(r'"mkkMemberOid":"(\w+)"[^{}]{0,600}?"stockCode":"([^"]+)"', text)
    return {symbol.strip(): oid for oid, codes in pairs for symbol in codes.split(",")}


def notices(html, code):
    blocks = []
    for hit in re.finditer(r'self\.__next_f\.push\((\[1,".*?"\])\)</script>', html):
        blocks.append(json.loads(hit[1])[1])
    payload = "".join(blocks)
    result = {}
    for match in re.finditer(r'"disclosureBasic":\{', payload):
        item, _ = DECODER.raw_decode(payload, match.end() - 1)
        if code not in [v.strip() for v in (item.get("stockCode") or "").split(",")]:
            continue
        stamp = datetime.strptime(item["publishDate"], "%d.%m.%Y %H:%M:%S")
        idx = int(item["disclosureIndex"])
        result[idx] = dict(symbol=code + ".IS", published=stamp.isoformat(), id=idx,
                           kind=item["disclosureClass"], title=item.get("title") or "",
                           summary=item.get("summary") or "", year=item.get("year"),
                           period=item.get("period"), modified=item.get("isChanged"))
    return list(result.values())


def statement(idx):
    file = CACHE / f"{idx}.html.gz"
    if file.exists():
        return True
    try:
        doc = get("Bildirim/" + str(idx))
        if "taxonomy-field-name" not in doc:
            print("unsupported", idx, flush=True)
            return False
        temp = file.with_suffix(".part")
        temp.write_bytes(gzip.compress(doc.encode(), compresslevel=2))
        temp.replace(file)
        return True
    except requests.RequestException as exc:
        print(idx, type(exc).__name__, flush=True)
        return False


def run(refresh=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    mapping = members(get("bist-sirketler"))
    from package.routers.market import BIST30_SYMBOLS
    codes = sorted(BIST30_SYMBOLS)
    today = datetime.now(ISTANBUL).date().isoformat()

    def query(code):
        target = CACHE / f"{code}_{today}.json"
        if target.exists() and not refresh:
            return json.loads(target.read_text(encoding="utf8"))
        if code not in mapping:
            print("unmapped", code, flush=True)
            return []
        rows = notices(get("bildirim-sorgu-sonuc?member=" + mapping[code]), code)
        if rows:
            target.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
        else:
            print("no announcements", code, flush=True)
        return rows

    for code in codes:
        query(code)
    # Keep previous daily snapshots when a disclosure leaves the search window.
    items = {}
    for path in sorted(CACHE.glob("*_????-??-??.json")):
        for row in json.loads(path.read_text(encoding="utf8")):
            items.setdefault((row["symbol"], row["id"]), row)
    frame = pd.DataFrame(items.values()).sort_values(["symbol", "published", "id"])
    frame.to_csv(CACHE / "announcements.csv.gz", index=False)
    download_statements(frame)


def download_statements(frame):
    dates = pd.to_datetime(frame.published, format="mixed").dt.tz_localize(ISTANBUL)
    events("announcements", frame, dates, text="title", keys=["symbol","id"])
    reports = frame[frame.kind.eq("FR") & frame.title.eq("Finansal Rapor")].copy()
    reports.sort_values(["published", "id"], ascending=False, inplace=True)
    reports["order"] = reports.groupby("symbol").cumcount()
    ids = reports.sort_values(["order", "symbol"]).id.unique()
    print("companies", frame.symbol.nunique(), "financials", len(ids), flush=True)
    total = 0
    for i, idx in enumerate(ids, 1):
        total += statement(idx)
        if i % 25 == 0:
            print(i, total, flush=True)
    print("downloaded", total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume:
        download_statements(pd.read_csv(CACHE / "announcements.csv.gz"))
    else:
        run(args.refresh)
