from fastapi import APIRouter, HTTPException
import requests
import os
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime
import yfinance as yf
from ..symbols import ISTANBUL, resolve
from ..headlines import latest
from ..hybrid import load_news, SENTIMENT

load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env")

router = APIRouter(prefix="/news", tags=["news"])

NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")

def with_sentiment(articles):
    model = load_news()
    if articles and model:
        probs = model.predict([a["title"] for a in articles])
        for article, p in zip(articles, probs):
            article["sentiment"] = SENTIMENT[int(p.argmax())]
            article["sentiment_score"] = round(float(p[2] - p[0]), 4)
    return articles


@router.get("/bist30")
def get_bist30_news():
    if os.getenv("BIST_OFFLINE") == "1":
        from ..replay import disclosures
        from .market import BIST30_SYMBOLS
        return disclosures(BIST30_SYMBOLS)
    if not NEWS_API_KEY:
        feed = latest("BIST")
        if feed is None:
            raise HTTPException(503, detail="Haberler alınamadı")
        return with_sentiment([dict(a, published_at=a["published_at"][:10]) for a in feed[:40]])

    url = "https://newsapi.org/v2/everything"
    # Sadece borsa/piyasa/yatırım odaklı haberler
    params = {
        "q": (
            "BIST30 OR BİST30 OR \"borsa İstanbul\" OR \"hisse senedi\" OR "
            "\"BIST 100\" OR \"Borsa İstanbul\" OR THYAO OR GARAN OR AKBNK OR "
            "\"faiz kararı\" OR \"merkez bankası\" OR \"piyasalar\" OR \"endeks\""
        ),
        "language": "tr",
        "sortBy": "publishedAt",
        "pageSize": 40,
    }

    # Alakasız anahtar kelimeler — bu kelimeleri içeren haberleri filtrele
    BLACKLIST = [
        "öğretmen", "cinayet", "okul", "müdür", "eğitim",
        "trafik", "deprem", "futbol", "spor", "magazin",
        "siyaset", "seçim", "mahkeme", "dava", "tutuklama",
    ]

    try:
        response = requests.get(url, params=params, headers={"X-Api-Key": NEWS_API_KEY}, timeout=10)
        data = response.json()

        if data.get("status") != "ok":
            raise HTTPException(status_code=502, detail=data.get("message", "NewsAPI hatası"))

        articles = []
        for a in data.get("articles", []):
            title = a.get("title") or ""
            description = a.get("description") or ""

            if title == "[Removed]":
                continue

            # Kara listedeki kelimelerden herhangi birini içeriyorsa atla
            combined = (title + " " + description).lower()
            if any(kw in combined for kw in BLACKLIST):
                continue

            articles.append({
                "title": title,
                "description": description,
                "url": a.get("url") or "",
                "source": (a.get("source") or {}).get("name") or "",
                "published_at": (a.get("publishedAt") or "")[:19].replace("T", " "),
                "image_url": a.get("urlToImage") or "",
            })

        return with_sentiment(articles)

    except (requests.RequestException, HTTPException, ValueError) as e:
        feed = latest("BIST")
        if feed is None:
            raise HTTPException(status_code=502, detail="Haberler alınamadı") from e
        return with_sentiment([dict(a, published_at=a["published_at"][:10]) for a in feed[:40]])


@router.get("/stock/{symbol}")
def get_stock_news(symbol: str):
    try:
        code = resolve(symbol)
    except ValueError as exc:
        raise HTTPException(404, detail="İşlem kodu kullanılamıyor") from exc
    if os.getenv("BIST_OFFLINE") == "1":
        from ..replay import disclosures
        return disclosures([code])
    feed = latest(code)
    if feed is None:
        raise HTTPException(503, detail="Haber kaynağına ulaşılamıyor")
    if not feed:
        return []
    # A daily price is context only and never an input to sentiment inference.
    by_day = {}
    try:
        hist = yf.Ticker(code + ".IS").history(period="1mo", auto_adjust=False, timeout=8)
        prev = None
        for stamp, close in hist["Close"].dropna().items():
            if prev and stamp.date() < datetime.now(ISTANBUL).date():
                by_day[stamp.date()] = (float(close), round(float(close / prev - 1) * 100, 2))
            prev = close
    except Exception:
        pass
    articles = []
    for article in feed[:30]:
        stamp = datetime.fromisoformat(article["published_at"]).astimezone(ISTANBUL)
        close, change = by_day.get(stamp.date(), (None, None))
        articles.append(dict(article, published_at=stamp.isoformat(), price_close=close,
                             price_change_pct=change, image_url="", description=""))
    return with_sentiment(articles)
