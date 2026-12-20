"""Evaluate the frozen model with a class-balanced decision rule."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from package.ensemble import Ensemble, MODEL_PATH
from package.hybrid import ARTIFACT, NewsModel, blend, score_articles
from package.headlines import symbols_in
from package.features import training_frame
from .train_model import metrics
from .train_hybrid import align

DATA = Path("data/processed")


def compare_rules(frame, sentiment, model, articles):
    scored = score_articles(articles.to_dict("records"), sentiment)
    news = align(frame, scored)
    probs = blend(model.predict_proba(frame), news, sentiment.weights)
    y = frame.target.to_numpy()
    result = {"rows": len(frame), "with_news": int((news[:, 3] > 0).sum()),
              "hold_accuracy": float((y == 1).mean())}
    for name, power in (("raw", 0), ("sqrt", .5), ("balanced", 1)):
        prediction = (probs / np.power(model.prior, power)).argmax(axis=1)
        result[name] = metrics(y, probs, prediction)
    return result


if __name__ == "__main__":
    report = json.loads(Path("reports/expanded.json").read_text())
    folder = MODEL_PATH.parent / "expanded"
    model = Ensemble.load(folder / MODEL_PATH.name)
    sentiment = NewsModel.load(folder / ARTIFACT.name)
    recent = pd.read_csv(DATA / "recent_headlines.csv").dropna()
    recent = recent[[symbols_in(r.title) == [r.symbol] for r in recent.itertuples()]]
    results = {}
    for name in ("recent", "unseen_symbols"):
        panel = training_frame(pd.read_csv(DATA / f"{name}.csv"))
        results[name] = compare_rules(panel[panel.date > report["cutoff"]], sentiment, model, recent)
        for rule in ("raw", "sqrt", "balanced"):
            print(name, rule, results[name][rule])
    Path("reports/decisions.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
