"""Public Turkish headlines. Cache by symbol to share requests with the news screen."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
import logging
import re
import time
from xml.etree import ElementTree

import requests

ALIASES = {
    "THYAO": ("Türk Hava Yolları", "THY"), "ASELS": ("Aselsan",),
    "GARAN": ("Garanti BBVA", "Garanti Bankası"), "AKBNK": ("Akbank",),
    "SISE": ("Şişecam",), "EREGL": ("Ereğli Demir Çelik", "Erdemir"),
    "KCHOL": ("Koç Holding",), "SASA": ("Sasa Polyester",), "HEKTS": ("Hektaş",),
    "PETKM": ("Petkim",), "FROTO": ("Ford Otosan",), "ISCTR": ("İş Bankası",),
    "AYGAZ": ("Aygaz",), "MGROS": ("Migros",), "SOKM": ("Şok Market",),
    "TCELL": ("Turkcell",), "TUPRS": ("Tüpraş",), "YKBNK": ("Yapı Kredi",),
    "TTKOM": ("Türk Telekom",), "ULKER": ("Ülker",), "BIMAS": ("BİM Birleşik", "BİM"),
    "ENKAI": ("Enka İnşaat",), "HALKB": ("Halkbank",), "VAKBN": ("Vakıfbank",),
    "ANSGR": ("Anadolu Sigorta",), "SAHOL": ("Sabancı Holding",),
    "TRALT": ("Türk Altın İşletmeleri",), "PGSUS": ("Pegasus",),
    "TOASO": ("Tofaş",), "ARCLK": ("Arçelik",),
}


def normalize(title):
    return " ".join(re.findall(r"[a-z0-9]+", title.translate(
        str.maketrans("ıİşŞçÇğĞüÜöÖ", "iissccgguuoo")).lower()))


# Use case-sensitive ticker matching for SISE, which is also an ordinary word.
PATTERNS = {code: re.compile(r"\b(?:" + "|".join(re.escape(normalize(name)) for name in
            (*names, code) if not (code == "SISE" and name == code)) + r")\b")
            for code, names in ALIASES.items()}


def symbols_in(title):
    text = normalize(title)
    return [code for code, pattern in PATTERNS.items()
            if pattern.search(text) or (code == "SISE" and re.search(r"\bSISE\b", title))]


def rss(code, period="when:7d", *, aliases=ALIASES, identify=symbols_in):
    if code not in aliases and code != "BIST":
        return []
    query = " OR ".join(f'"{word}"' for word in (code, *aliases.get(code, ())))
    response = requests.get("https://news.google.com/rss/search", timeout=10,
                            params=dict(q=f"({query}) {period}", hl="tr", gl="TR", ceid="TR:tr"))
    response.raise_for_status()
    articles = []
    for item in ElementTree.fromstring(response.content).findall(".//item"):
        source = item.findtext("source") or ""
        title = (item.findtext("title") or "").removesuffix(" - " + source).strip()
        if code != "BIST" and identify(title) != [code]:
            continue
        try:
            published = parsedate_to_datetime(item.findtext("pubDate")).astimezone(timezone.utc)
        except (ValueError, TypeError, AttributeError):
            continue
        if published > datetime.now(timezone.utc):
            continue
        articles.append(dict(symbol=code, title=title, source=source,
                             published_at=published.isoformat(), url=item.findtext("link") or ""))
    return sorted(articles, key=lambda item: item["published_at"], reverse=True)


@lru_cache(maxsize=96)
def _cached(code, bucket):
    try:
        return rss(code)
    except (requests.RequestException, ElementTree.ParseError):
        logging.getLogger(__name__).warning("News feed unavailable for %s", code)
        return None


def latest(code):
    return _cached(code, int(time.time() // 900))
