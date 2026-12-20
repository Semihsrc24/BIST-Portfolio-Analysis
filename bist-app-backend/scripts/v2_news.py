"""Fit sentiment from freshly downloaded dated titles. Never reuse outcome text as price labels."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from threadpoolctl import threadpool_limits

from package.headlines import normalize, symbols_in
from package.hybrid import NewsModel, SENTIMENT, vectorizer
from package.symbols import ISTANBUL
from .download_checks import articles

DATA = Path("data/v2")
MODEL = Path("saved_models/v2/news.json.gz")


def clean(raw):
    stamp = pd.to_datetime(raw.tarih + " " + raw.saat, errors="coerce")
    words = raw.konu.fillna("").map(normalize)
    y = raw.label.map({label: i for i, label in enumerate(SENTIMENT)})
    mask = stamp.notna() & (words.str.len() >= 4) & y.notna()
    data = pd.DataFrame(dict(published_at=stamp[mask], key=words[mask], title=raw.konu[mask], y=y[mask]))
    data = data.sort_values("published_at").copy()
    data.published_at = data.published_at.dt.tz_localize(ISTANBUL)
    # Only labels known before 2021 can affect the classifier or its vocabulary.
    train = data[data.published_at.dt.year < 2021]
    conflict = train.groupby("key").y.transform("nunique") > 1
    train = train[~conflict].drop_duplicates("key")
    valid = data[(data.published_at.dt.year == 2021) & ~data.key.isin(train.key)].drop_duplicates("key")
    audit = dict(rows=len(raw), invalid=int((~mask).sum()), conflicting_training_rows=int(conflict.sum()),
                 repeated_training_rows=int(len(conflict)-conflict.sum()-len(train)),
                 train=len(train), validation=len(valid))
    return train, valid, data, audit


def main():
    train, valid, data, audit = clean(pd.read_csv(DATA / "headlines.csv.gz"))
    tfidf = vectorizer(min_df=3, max_features=60000)
    x = tfidf.fit_transform(train.key)
    with threadpool_limits(limits=3):
        model = LogisticRegression(C=2., max_iter=400, class_weight="balanced").fit(x, train.y)
    text = NewsModel(tfidf, model.coef_, model.intercept_, np.zeros((4,3)))
    text.save(MODEL)
    pred = NewsModel.load(MODEL).predict(valid.title).argmax(axis=1)
    audit["scores"] = classification_report(valid.y, pred, target_names=SENTIMENT, output_dict=True, zero_division=0)
    # Repeated headlines on different dates are handled inside the rolling window.
    daily = data[data.published_at.dt.year >= 2021].drop_duplicates(["published_at", "key"]).copy()
    universe = set((DATA / "candidates.txt").read_text().split())
    def identify(title):
        import re
        hit = set(re.findall(r"\b[A-Z0-9]{4,5}\b", title)) & universe
        hit.update(symbols_in(title))
        return next(iter(hit)) if len(hit) == 1 else None
    daily["symbol"] = daily.title.map(identify)
    daily = daily.dropna(subset=["symbol"]).copy()
    daily[["neg", "neutral", "pos"]] = text.predict(daily.title)
    daily["key"] = pd.util.hash_pandas_object(daily.key, index=False).astype(str)
    articles("tone", daily)
    daily[["symbol", "published_at", "key", "neg", "neutral", "pos"]].to_csv(DATA/"tone.csv.gz", index=False)
    audit.update(scored=len(daily), symbols=daily.symbol.nunique(), through=str(daily.published_at.max()))
    Path("reports/v2_news.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    print(audit)


if __name__ == "__main__":
    main()
