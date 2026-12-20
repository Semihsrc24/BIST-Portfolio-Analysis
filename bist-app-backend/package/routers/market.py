from fastapi import APIRouter, HTTPException
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import requests
import os
from ..symbols import ISTANBUL, active_codes, fresh_quote, resolve
import time

router = APIRouter(prefix="/market", tags=["market"])

# Yahoo Finance session (cookie tabanlı erişim)
_yahoo_session: requests.Session | None = None
_yahoo_session_time: float = 0
SESSION_TTL = 3600  # 1 saat


def _get_yahoo_session() -> requests.Session:
    global _yahoo_session, _yahoo_session_time
    if _yahoo_session is None or (time.time() - _yahoo_session_time) > SESSION_TTL:
        session = requests.Session()
        session.get(
            "https://finance.yahoo.com",
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
            timeout=10,
        )
        _yahoo_session = session
        _yahoo_session_time = time.time()
    return _yahoo_session

BIST30_SYMBOLS = active_codes([
    "THYAO", "ASELS", "GARAN", "AKBNK", "SISE",
    "EREGL", "KCHOL", "SASA", "HEKTS", "PETKM",
    "FROTO", "ISCTR", "AYGAZ", "MGROS", "SOKM",
    "TCELL", "TUPRS", "YKBNK", "TTKOM", "ULKER",
    "BIMAS", "HALKB", "VAKBN", "ENKAI", "ANSGR",
    "SAHOL", "TRALT", "PGSUS", "TOASO", "ARCLK"
])

BIST30_DOMAINS = {
    "THYAO": "turkishairlines.com",
    "ASELS": "aselsan.com.tr",
    "GARAN": "garantibbva.com.tr",
    "AKBNK": "akbank.com",
    "SISE":  "sisecam.com",
    "EREGL": "erdemir.com.tr",
    "KCHOL": "koc.com.tr",
    "SASA":  "sasa.com",
    "HEKTS": "hektas.com.tr",
    "PETKM": "petkim.com.tr",
    "FROTO": "fordotosan.com.tr",
    "ISCTR": "isbank.com.tr",
    "AYGAZ": "aygaz.com.tr",
    "MGROS": "migros.com.tr",
    "SOKM":  "sokmarket.com.tr",
    "TCELL": "turkcell.com.tr",
    "TUPRS": "tupras.com.tr",
    "YKBNK": "yapikredi.com.tr",
    "TTKOM": "turktelekom.com.tr",
    "ULKER": "ulker.com.tr",
    "BIMAS": "bim.com.tr",
    "HALKB": "halkbank.com.tr",
    "VAKBN": "vakifbank.com.tr",
    "ENKAI": "enka.com",
    "ANSGR": "anadolusigorta.com.tr",
    "SAHOL": "sabanci.com",
    "TRALT": "kozaaltin.com.tr",
    "PGSUS": "flypgs.com",
    "TOASO": "tofas.com.tr",
    "ARCLK": "arcelik.com",
}

BIST30_NAMES = {
    "THYAO": "Türk Hava Yolları",
    "ASELS": "Aselsan",
    "GARAN": "Garanti BBVA",
    "AKBNK": "Akbank",
    "SISE":  "Şişecam",
    "EREGL": "Ereğli Demir Çelik",
    "KCHOL": "Koç Holding",
    "SASA":  "Sasa Polyester",
    "HEKTS": "Hektaş",
    "PETKM": "Petkim",
    "FROTO": "Ford Otosan",
    "ISCTR": "İş Bankası",
    "AYGAZ": "Aygaz",
    "MGROS": "Migros",
    "SOKM":  "Şok Market",
    "TCELL": "Turkcell",
    "TUPRS": "Tüpraş",
    "YKBNK": "Yapı Kredi",
    "TTKOM": "Türk Telekom",
    "ULKER": "Ülker Bisküvi",
    "BIMAS": "BİM Mağazalar",
    "HALKB": "Halkbank",
    "VAKBN": "Vakıfbank",
    "ENKAI": "Enka İnşaat",
    "ANSGR": "Anadolu Sigorta",
    "SAHOL": "Sabancı Holding",
    "TRALT": "Türk Altın",
    "PGSUS": "Pegasus",
    "TOASO": "Tofaş Otomobil",
    "ARCLK": "Arçelik",
}

@router.get("/symbols")
def symbols():
    return {"symbols": BIST30_SYMBOLS}


INDICES = [
    {"key": "XU100.IS",  "label": "BIST 100",  "suffix": ""},
    {"key": "USDTRY=X",  "label": "USD/TRY",   "suffix": "₺"},
    {"key": "EURTRY=X",  "label": "EUR/TRY",   "suffix": "₺"},
    {"key": "GC=F",      "label": "Altın (ons)", "suffix": "$"},
]


@router.get("/indices")
def get_indices():
    """Endeks ve döviz kurları (BIST100, USD/TRY, EUR/TRY, Altın)"""
    if os.getenv("BIST_OFFLINE") == "1":
        from ..replay import indices
        return indices()
    session = _get_yahoo_session()
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
    out = []
    for item in INDICES:
        try:
            r = session.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{item['key']}?interval=1d&range=2d",
                headers=headers,
                timeout=8,
            )
            if r.status_code != 200:
                raise ValueError(f"HTTP {r.status_code}")
            data = r.json()
            meta = data["chart"]["result"][0]["meta"]
            cp = float(meta.get("regularMarketPrice") or 0)
            pp = float(meta.get("chartPreviousClose") or cp)
            if cp <= 0:
                raise ValueError("fiyat yok")
            ch = ((cp - pp) / pp * 100) if pp else 0.0
            out.append({
                "label": item["label"],
                "suffix": item["suffix"],
                "price": round(cp, 4),
                "change_percent": round(ch, 4),
            })
        except Exception as e:
            print(f"Endeks hatası {item['key']}: {e}")
    return out


_market_lock = Lock()
_market_cache = None


@router.get("/bist30")
def get_bist30():
    # The market, favorites and dashboard can request this list at the same time.
    if os.getenv("BIST_OFFLINE") == "1":
        from ..replay import watchlist
        return watchlist(BIST30_SYMBOLS, BIST30_NAMES)
    global _market_cache
    with _market_lock:
        if _market_cache and time.monotonic() < _market_cache[0]:
            return _market_cache[1]
        rows = _fetch_watchlist()
        _market_cache = (time.monotonic() + 20, rows)
        return rows


def _fetch_watchlist():
    """Return only recent, traded quotes for the watchlist."""
    try:
        session = _get_yahoo_session()
    except requests.RequestException as exc:
        raise HTTPException(503, detail="Piyasa verisine ulaşılamıyor") from exc
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}

    def quote(symbol):
        yahoo_symbol = f"{symbol}.IS"
        try:
            r = session.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}?interval=1d&range=2d",
                headers=headers,
                timeout=8,
            )
            if r.status_code != 200:
                raise ValueError(f"HTTP {r.status_code}")

            data = r.json()
            result = data["chart"]["result"][0]
            meta = result["meta"]
            if not fresh_quote(meta, symbol):
                return None
            current_price = float(meta.get("regularMarketPrice") or 0)
            closes = [v for v in result["indicators"]["quote"][0]["close"] if v is not None]
            prev_price = float(closes[-2] if len(closes) > 1 else meta.get("chartPreviousClose") or current_price)

            if current_price <= 0:
                raise ValueError("Fiyat sıfır")

            change_percent = ((current_price - prev_price) / prev_price * 100) if prev_price else 0.0
            domain = BIST30_DOMAINS.get(symbol, "")
            logo_url = f"https://www.google.com/s2/favicons?domain={domain}&sz=64" if domain else ""
            return {
                "symbol": symbol,
                "name": BIST30_NAMES.get(symbol, symbol),
                "price": round(current_price, 4),
                "change_percent": round(change_percent, 4),
                "logo_url": logo_url,
            }
        except Exception as e:
            print(f"Veri alınamadı {symbol}: {e}")

    with ThreadPoolExecutor(max_workers=5) as pool:
        stocks_data = [row for row in pool.map(quote, BIST30_SYMBOLS) if row]
    if not stocks_data:
        raise HTTPException(status_code=404, detail="BIST30 verisi bulunamadı")

    return stocks_data


@router.get("/stock/{symbol}")
def get_stock_detail(symbol: str, period: str = "1mo"):
    try:
        symbol = resolve(symbol)
    except ValueError as exc:
        raise HTTPException(404, detail="Geçerli işlem kodu bulunamadı") from exc
    if os.getenv("BIST_OFFLINE") == "1":
        from ..replay import quote
        return quote(symbol, BIST30_NAMES.get(symbol, symbol), period)
    yahoo_symbol = symbol + ".IS"

    # Period → Yahoo Finance range/interval eşleşmesi
    period_map = {
        "1d":  ("1d",  "5m"),
        "1w":  ("5d",  "1h"),
        "1mo": ("1mo", "1d"),
        "3mo": ("3mo", "1d"),
        "6mo": ("6mo", "1d"),
        "1y":  ("1y",  "1d"),
    }
    yf_range, yf_interval = period_map.get(period, ("1mo", "1d"))

    current_price = None
    prev_price = None
    chart_data = []

    # Yahoo Finance'den çek
    try:
        session = _get_yahoo_session()
        r = session.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}"
            f"?interval={yf_interval}&range={yf_range}",
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"},
            timeout=10,
        )
        if r.status_code == 200:
            data = r.json()
            result = data["chart"]["result"][0]
            meta = result["meta"]
            if not fresh_quote(meta, symbol):
                raise ValueError("Stale quote")
            current_price = float(meta.get("regularMarketPrice") or 0) or None
            prev_price = float(meta.get("chartPreviousClose") or 0) or None

            timestamps = result.get("timestamp", [])
            quote = result["indicators"]["quote"][0]
            closes = quote.get("close", [])
            opens  = quote.get("open",  [])
            highs  = quote.get("high",  [])
            lows   = quote.get("low",   [])

            from datetime import datetime
            for i, ts in enumerate(timestamps):
                c = closes[i] if i < len(closes) else None
                o = opens[i]  if i < len(opens)  else None
                h = highs[i]  if i < len(highs)  else None
                l = lows[i]   if i < len(lows)   else None
                if c is None:
                    continue
                date_str = datetime.fromtimestamp(ts, ISTANBUL).strftime(
                    "%Y-%m-%d %H:%M" if yf_interval in ("5m", "1h") else "%Y-%m-%d"
                )
                chart_data.append({
                    "date":  date_str,
                    "open":  round(float(o), 4) if o is not None else round(float(c), 4),
                    "high":  round(float(h), 4) if h is not None else round(float(c), 4),
                    "low":   round(float(l), 4) if l is not None else round(float(c), 4),
                    "close": round(float(c), 4),
                })
    except Exception as e:
        print(f"Yahoo Finance chart hatası {symbol}: {e}")

    if not chart_data or current_price is None:
        raise HTTPException(status_code=404, detail=f"Hisse verisi bulunamadı: {symbol}")

    if yf_interval == '1d' and len(chart_data) > 1:
        prev_price = chart_data[-2]['close']
    prev_price = prev_price or current_price
    change = ((current_price - prev_price) / prev_price * 100) if prev_price else 0.0

    return {
        "symbol": symbol,
        "name": yahoo_symbol,
        "price": round(current_price, 4),
        "change_percent": round(change, 4),
        "chart": chart_data,
    }
