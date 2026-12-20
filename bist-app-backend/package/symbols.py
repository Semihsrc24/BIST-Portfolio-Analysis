"""Ticker lifecycle. A network failure is never evidence of a delisting."""
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

ISTANBUL = ZoneInfo("Europe/Istanbul")
EVENTS = json.loads((Path(__file__).resolve().parents[1] / "data/symbol_events.json").read_text())
DELISTED = EVENTS["delisted"]
CHANGES = EVENTS["changes"]


def resolve(symbol: str, as_of: date | None = None) -> str:
    code = symbol.strip().upper().removesuffix(".IS")
    if not re.fullmatch("[A-Z0-9]{2,10}", code):
        raise ValueError("Geçersiz sembol")
    day = (as_of or datetime.now(ISTANBUL).date()).isoformat()
    seen = set()
    while code in CHANGES and CHANGES[code]["date"] <= day:
        if code in seen:
            raise ValueError("Ambiguous code history")
        seen.add(code)
        code = CHANGES[code]["to"]
    if code in DELISTED and (not DELISTED[code] or DELISTED[code] <= day):
        raise ValueError("İşlem sırası kapalı")
    return code


def active_codes(symbols):
    codes = []
    for ticker in symbols:
        try:
            code = resolve(ticker)
        except ValueError:
            continue
        if code not in codes:
            codes.append(code)
    return codes


def last_weekday(today: date) -> date:
    # Conservative when an exchange holiday is not known.
    day = today - timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def fresh_quote(meta: dict, code: str) -> bool:
    if meta.get("symbol") != code + ".IS" or not meta.get("regularMarketTime"):
        return False
    today = datetime.now(ISTANBUL).date()
    stamp = datetime.fromtimestamp(meta["regularMarketTime"], ISTANBUL).date()
    return last_weekday(today) <= stamp <= today and (meta.get("regularMarketVolume") or 0) > 0
