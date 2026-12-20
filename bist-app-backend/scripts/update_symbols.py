"""Refresh Borsa Istanbul's permanent delisting and ticker change tables."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import requests
import xlrd

URL = "https://borsaistanbul.com/datum/"
CLOSED = "IslemSirasiKapananSirketler.xls"
RENAMED = "payadvekoddegisiklikleri.zip"


def table(blob, start, changes=False):
    book = xlrd.open_workbook(file_contents=blob)
    sheet = book.sheet_by_index(0)
    if sheet.cell_value(start - 1, 0).strip() != ("CODE BEFORE CHANGE" if changes else "CODE"):
        raise ValueError("BIST table format changed")
    entries = {}
    for i in range(start, sheet.nrows):
        stamp = sheet.cell_value(i, 2)
        when = xlrd.xldate_as_datetime(stamp, book.datemode).date().isoformat() if stamp else None
        for token in sheet.cell_value(i, 0).split():
            code = re.split(r"[.:]", token)[0].upper()
            if not code.isalnum() or code in entries:
                raise ValueError(f"Review ambiguous ticker {code}")
            if changes:
                new = sheet.cell_value(i, 1).strip().upper()
                if not new.isalnum() or not when:
                    raise ValueError(f"Review new code for {code}")
                entries[code] = {"to": new, "date": when}
            else:
                entries[code] = when
    if not entries:
        raise ValueError("Empty table")
    return entries


def read(name, cache):
    if cache:
        return (cache / name).read_bytes()
    response = requests.get(URL + name, timeout=30)
    response.raise_for_status()
    return response.content


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", type=Path)
    args = parser.parse_args()
    closed = table(read(CLOSED, args.local_dir), 4)
    with ZipFile(BytesIO(read(RENAMED, args.local_dir))) as archive:
        changes = table(archive.read("PayKoduDegisiklikleri.xls"), 5, changes=True)
    report = {"retrieved": datetime.now(ZoneInfo("Europe/Istanbul")).date().isoformat(), "sources": [URL + CLOSED, URL + RENAMED],
              "delisted": closed, "changes": changes}
    path = Path("data/symbol_events.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"{len(closed)} delisted codes, {len(changes)} changes")
