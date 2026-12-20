"""Time-bounded Turkish headline sentiment and learned probability fusion."""
from functools import lru_cache
import hashlib
import gzip
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer

from .ensemble import MODEL_PATH, serving_directory, serving_variant
from .headlines import normalize
from .symbols import ISTANBUL

ARTIFACT = Path(__file__).resolve().parents[1] / "saved_models" / "news.json.gz"
SENTIMENT = ["Negatif", "Nötr", "Pozitif"]
WINDOW = pd.Timedelta(days=3)


def vectorizer(**kwargs):
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=False, **kwargs)


class NewsModel:
    def __init__(self, tfidf, coef, intercept, weights):
        self.tfidf = tfidf
        self.coef = coef
        self.intercept = intercept
        self.weights = weights
        self.technical_sha256 = None

    def predict(self, titles):
        x = self.tfidf.transform([normalize(t) for t in titles])
        p = softmax(x @ self.coef.T + self.intercept, axis=1)
        p[x.getnnz(axis=1) == 0] = [0., 1., 0.]
        return p

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf8") as f:
            json.dump(dict(version=1, technical_sha256=self.technical_sha256, words=self.tfidf.get_feature_names_out().tolist(),
                           idf=self.tfidf.idf_.tolist(), coef=self.coef.tolist(),
                           intercept=self.intercept.tolist(), weights=self.weights.tolist()), f)
        tmp.replace(path)

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf8") as f:
            data = json.load(f)
        if data["version"] != 1 or np.shape(data["weights"]) != (4, 3):
            raise ValueError("Incompatible news model")
        tfidf = vectorizer(vocabulary={w: i for i, w in enumerate(data["words"])})
        tfidf.idf_ = np.array(data["idf"])
        model = cls(tfidf, np.array(data["coef"]), np.array(data["intercept"]), np.array(data["weights"]))
        model.technical_sha256 = data.get("technical_sha256")
        return model


@lru_cache(maxsize=1)
def load_news():
    if serving_variant() == "v2":
        path = serving_directory() / "news.json.gz"
        try:
            return NewsModel.load(path)
        except (OSError, ValueError, KeyError, EOFError):
            return None
    folder = serving_directory()
    path = folder / ARTIFACT.name
    if not path.exists():
        return None
    try:
        model = NewsModel.load(path)
        if model.technical_sha256 != hashlib.sha256((folder / MODEL_PATH.name).read_bytes()).hexdigest():
            raise ValueError("Price model has changed. Refit news fusion")
        return model
    except (OSError, ValueError, KeyError, EOFError):
        logging.getLogger(__name__).exception("Could not read the news model")
        return None


def score_articles(articles, model):
    if not articles:
        return pd.DataFrame()
    news = pd.DataFrame(articles)[["symbol", "title", "published_at"]].dropna().copy()
    news["published_at"] = pd.to_datetime(news.published_at, utc=True, errors="coerce", format="mixed")
    news["key"] = news.title.map(normalize)
    news = news.dropna().loc[lambda x: x.key.str.len() > 0].sort_values("published_at")
    news = news.drop_duplicates(["symbol", "published_at", "key"])
    if not news.empty:
        news[["neg", "neutral", "pos"]] = model.predict(news.title)
    return news


def news_features(dates, news):
    """Previous 72h before each Istanbul date. No same-day or future headlines."""
    result = np.zeros((len(dates), 4))
    if news.empty:
        return result
    if news.symbol.nunique() != 1:
        raise ValueError("Expected one ticker for news aggregation")
    news = news.sort_values("published_at")
    stamps = pd.DatetimeIndex(news.published_at).as_unit("ns").asi8
    cutoffs = pd.DatetimeIndex(dates).normalize().tz_localize(ISTANBUL).as_unit("ns").asi8
    starts = np.searchsorted(stamps, cutoffs - WINDOW.value)
    stops = np.searchsorted(stamps, cutoffs)
    probs = news[["neg", "neutral", "pos"]].to_numpy()
    titles = news.key.to_numpy()
    for i in np.flatnonzero(stops > starts):
        start, stop = starts[i], stops[i]
        pick = start + np.unique(titles[start:stop], return_index=True)[1]
        age = (cutoffs[i] - stamps[pick]) / pd.Timedelta(days=1).value
        mean = np.average(probs[pick], axis=0, weights=np.exp2(-age))
        result[i] = [mean[2] - mean[0], mean[1], min(np.log1p(len(pick)), 3.), len(pick)]
    return result


def blend(technical, news, weights):
    """Learned shift to class log probabilities, exact identity without news."""
    out = np.array(technical, copy=True, dtype=float)
    mask = news[:, 3] > 0
    if mask.any():
        x = news[mask].copy()
        x[:, 3] = 1.
        out[mask] = softmax(np.log(np.clip(out[mask], 1e-12, 1)) + x @ weights, axis=1)
    return out
