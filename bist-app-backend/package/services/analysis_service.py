"""Route detail and watchlist requests to the same ranker or legacy classifier."""
from functools import lru_cache
import logging
import os
from pathlib import Path

import pandas as pd
import yfinance as yf

from ..ensemble import Ensemble, serving_directory, serving_variant
from ..features import FEATURES, HORIZON, LABELS, features
from ..quality import clean_prices
from ..headlines import latest
from ..fundamentals import lookup
from ..v2_predict import Predictor, transform, news_archive, calendar
from ..hybrid import blend, load_news, news_features, score_articles
from ..symbols import ISTANBUL, last_weekday, resolve

MODEL_PATH = serving_directory() / "policy.json"
DATA = Path(__file__).resolve().parents[2] / "data"
RAW_DATA = DATA / "v2/prices.csv.gz"
logger = logging.getLogger(__name__)


class ModelUnavailable(Exception):
    pass


@lru_cache(maxsize=1)
def load_model_assets():
    try:
        variant = serving_variant()
        if variant == "v4":
            from .ranking_service import load_v4_assets
            if not MODEL_PATH.is_file():
                raise ModelUnavailable("V4 policy missing")
            return load_v4_assets()
        if variant == "v2":
            return Predictor(MODEL_PATH.parent)
        return Ensemble.load(MODEL_PATH)
    except Exception as exc:
        logger.exception("Signal model could not be loaded")
        raise ModelUnavailable from exc


@lru_cache(maxsize=1)
def archive():
    # Already validated on export. Keep only the last two years for the web demo.
    chunks = pd.read_csv(RAW_DATA, parse_dates=["date"], chunksize=75000)
    days = calendar()
    if len(days) == 0:
        raise ValueError("Missing archive calendar")
    start = days[max(0,len(days)-520)]
    small = pd.concat([chunk[chunk.date>=start] for chunk in chunks],ignore_index=True)
    clean, _ = clean_prices(small)
    return {key: part for key,part in clean.groupby("symbol") if part.date.max()==days.max()}


def completed_session(now):
    # Local grace period for the daily provider bar. No partial bars before 19:00.
    if now.weekday() < 5 and now.hour >= 19:
        return now.date()
    return last_weekday(now.date())


def fetch_history(ticker: str) -> tuple[pd.DataFrame, str]:
    if os.getenv("BIST_OFFLINE") == "1":
        if RAW_DATA.exists() and ticker in archive():
            return archive()[ticker], "archive"
        raise ValueError("Arşivde veri yok")
    try:
        data = yf.Ticker(ticker).history(period="2y", interval="1d", auto_adjust=False, timeout=8)
    except Exception as exc:
        logger.warning("History download failed for %s", ticker)
        raise ValueError("Veri alınamadı") from exc
    if data.empty:
        raise ValueError("Veri bulunamadı")
    data = data.rename_axis("date").reset_index().rename(columns=str.lower)
    data["date"] = pd.to_datetime(data.date).dt.tz_localize(None)
    now = pd.Timestamp.now(tz=ISTANBUL)
    expected = completed_session(now)
    data["symbol"] = ticker
    clean, _ = clean_prices(data[data.date.dt.date <= expected])
    if clean.empty or clean.date.max().date() != expected:
        raise ValueError("Güncel kapanış verisi yok")
    return clean, "yahoo"


def combine_news(ticker, source, day, technical):
    info = {"model_mode": "technical", "news_count": 0, "sentiment_score": None,
            "technical_up_probability": round(float(technical[0, 2]), 6)}
    if source == "archive":
        return technical[0], dict(info, news_status="archive")
    sentiment = load_news()
    if sentiment is None:
        return technical[0], dict(info, news_status="no_model")
    articles = latest(ticker.removesuffix(".IS"))
    if articles is None:
        return technical[0], dict(info, news_status="unavailable")
    data = news_features([day], score_articles(articles, sentiment))
    if not data[0, 3]:
        return technical[0], dict(info, news_status="no_news")
    combined = blend(technical, data, sentiment.weights)
    return combined[0], dict(info, model_mode="hybrid", news_count=int(data[0, 3]),
                             news_status="used", sentiment_score=round(float(data[0, 0]), 4))


def analyze_symbol(symbol: str) -> dict:
    variant = serving_variant()
    if variant == "v4":
        load_model_assets()
        from .ranking_service import RankingUnavailable, v4_analyze_symbol
        try:
            return v4_analyze_symbol(symbol)
        except RankingUnavailable as exc:
            raise ModelUnavailable from exc
    ticker = resolve(symbol) + ".IS"
    model = load_model_assets()
    history, source = fetch_history(ticker)
    frame = features(history)
    if len(frame) < 100:
        raise ValueError("Yetersiz geçmiş veri")
    row = frame.iloc[-1]
    if variant == "v2":
        code = ticker.removesuffix(".IS")
        state = "no_news"
        if source == "archive":
            articles = news_archive().get(code)
        else:
            text_model = load_news()
            feed = latest(code) if text_model else None
            articles = score_articles(feed, text_model) if feed else None
            if feed is None:
                state = "unavailable" if text_model else "no_model"
        x = transform(history,articles)
        pair, selected = model.predict(x)
        probs = pair[1]
        count = int(x["count"].iloc[-1])
        news_info = dict(model_mode="hybrid" if count and sum(model.mix[:2])>0 else "technical",
                         news_count=count, news_status="used" if count else state,
                         sentiment_score=round(float(x.tone.iloc[-1]),4) if count else None,
                         technical_up_probability=round(float(pair[0,2]),6))
    else:
        if len(frame)<200 or frame[FEATURES].iloc[-1].isna().any():
            raise ValueError("Yetersiz geçmiş veri")
        technical = model.predict_proba(frame.tail(1))
        probs, news_info = combine_news(ticker, source, row.date, technical)
        selected = int(model.decide(probs))
    try:
        _, kap = lookup(ticker,row.date,probs,False)
    except (OSError, ValueError, KeyError):
        logger.exception("KAP data unavailable")
        kap = None
    sell, hold, buy = [round(float(p), 6) for p in probs]
    # Separate heuristic, never used to rescale the predicted probabilities.
    risk = min(1.0, 10 * row.volatility_20d + 4 * max(0.0, -row.return_5d))
    return {
        **news_info,
        "kap": kap,
        "calibrated": False,
        "before_kap_up_probability": round(float(probs[2]), 6),
        "model_variant": variant,
        "missing_indicators": [],
        "symbol": ticker,
        "as_of": row.date.date().isoformat(),
        "source": source,
        "recommendation": LABELS[selected],
        "up_probability": buy,
        "sell_probability": sell,
        "hold_probability": hold,
        "risk_score": round(float(risk), 4),
        "confidence": (sell, hold, buy)[selected],
        "horizon_days": HORIZON,
        "reasons": [
            f"14 seanslık RSI {row.rsi14:.1f}",
            f"50 seanslık ortalamaya göre fiyat farkı %{row.price_vs_sma50 * 100:+.1f}",
            f"Son 5 seansta değişim %{row.return_5d * 100:+.1f}",
        ],
        "current_price": round(float(row.close), 4),
        "change_percent": round(float(row.return_1d * 100), 4),
    }
