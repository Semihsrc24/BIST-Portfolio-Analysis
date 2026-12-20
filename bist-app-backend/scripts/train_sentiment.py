"""Train on 2018-20, validate on 2021. Later labels never enter prediction."""
from pathlib import Path
import json

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from package.headlines import normalize
from package.hybrid import NewsModel, SENTIMENT, vectorizer
from package.symbols import ISTANBUL

SOURCE = Path("data/processed/headlines.csv.gz")
TEXT_PATH = Path("data/processed/sentiment.json.gz")


def read_archive():
    # The current download_headlines writer uses data/v2. Prefer the original
    # dated snapshot if a legacy experiment still has its own copy.
    source = SOURCE if SOURCE.is_file() else Path("data/v2/headlines.csv.gz")
    df = pd.read_csv(source)
    df["published_at"] = pd.to_datetime(df.tarih + " " + df.saat, errors="coerce").dt.tz_localize(ISTANBUL)
    df["title"] = df.konu.astype(str)
    df["key"] = df.title.map(normalize)
    return df.dropna().sort_values("published_at").drop_duplicates(["key", "tarih"])


def train():
    df = read_archive().drop_duplicates("key")
    df["y"] = df.label.map({label: i for i, label in enumerate(SENTIMENT)})
    dev = df[df.tarih < "2021-01-01"]
    valid = df[df.tarih.str.startswith("2021-")]
    tfidf = vectorizer(min_df=3, max_features=50000)
    x = tfidf.fit_transform(dev.key)
    with threadpool_limits(limits=2):
        lr = LogisticRegression(C=3., class_weight="balanced", max_iter=300).fit(x, dev.y)
    model = NewsModel(tfidf, lr.coef_, lr.intercept_, np.zeros((4, 3)))
    model.save(TEXT_PATH)
    loaded = NewsModel.load(TEXT_PATH)
    predicted = loaded.predict(valid.title).argmax(axis=1)
    report = dict(training=len(dev), validation=len(valid), features=x.shape[1],
                  labels=SENTIMENT, accuracy=accuracy_score(valid.y, predicted),
                  macro_f1=f1_score(valid.y, predicted, average="macro"),
                  majority_accuracy=float((valid.y == dev.y.mode()[0]).mean()))
    Path("reports/sentiment.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    train()
