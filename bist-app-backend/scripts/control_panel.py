"""Check one frozen model on additional tickers in the same time period."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import pandas as pd
from package.ensemble import Ensemble, MODEL_PATH
from package.features import training_frame
from package.headlines import normalize, symbols_in
from package.hybrid import ARTIFACT, NewsModel, score_articles
from .train_hybrid import compare
from .collect_headlines import collect

CONTROL = {
    "AKGRT": ("Aksigorta",), "ALFAS": ("Alfa Solar",), "ANELE": ("Anel Elektrik",),
    "AYDEM": ("Aydem Yenilenebilir",), "CANTE": ("Çan2 Termik",), "CEMTS": ("Çemtaş",),
    "EGEEN": ("Ege Endüstri",), "GSDHO": ("GSD Holding",), "GWIND": ("Galata Wind",),
    "LOGO": ("Logo Yazılım",), "KORDS": ("Kordsa",), "KAREL": ("Karel Elektronik",),
}
DATA = Path("data/processed")
RSS = DATA / "control_headlines.csv"


def identify(title):
    text = normalize(title)
    return symbols_in(title) + [code for code, aliases in CONTROL.items()
        if re.search(r"\b" + code + r"\b", title) or any(
            re.search(r"\b" + normalize(a) + r"\b", text) for a in aliases)]


def evaluate():
    report = json.loads(Path("reports/expanded.json").read_text())
    folder = MODEL_PATH.parent / "expanded"
    price = folder / MODEL_PATH.name
    sentiment = NewsModel.load(folder / ARTIFACT.name)
    digest = hashlib.sha256(price.read_bytes()).hexdigest()
    if digest != sentiment.technical_sha256 or digest != report["technical_sha256"]:
        raise ValueError("Model mismatch")
    prices = DATA / "control.csv"
    panel = training_frame(pd.read_csv(prices))
    panel = panel[panel.date > report["cutoff"]]
    symbols = set(panel.symbol)
    if symbols != {code + ".IS" for code in CONTROL} or symbols.intersection(report["added_symbols"]):
        raise ValueError("Unexpected control panel")
    for name in ("recent", "unseen_symbols"):
        if symbols.intersection(pd.read_csv(DATA / f"{name}.csv").symbol):
            raise ValueError("Control symbol overlaps with earlier evaluations")
    articles = pd.read_csv(RSS).dropna()
    articles = articles[[identify(r.title) == [r.symbol] for r in articles.itertuples()]]
    news = score_articles(articles.to_dict("records"), sentiment)
    result = compare(panel, Ensemble.load(price), sentiment, news)
    result.update(hold_accuracy=float((panel.target == 1).mean()), symbols=sorted(symbols),
                  technical_sha256=digest, headlines=len(news),
                  prices_sha256=hashlib.sha256(prices.read_bytes()).hexdigest(),
                  rss_sha256=hashlib.sha256(RSS.read_bytes()).hexdigest())
    Path("reports/control.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["rows"], result["with_news"], result["hold_accuracy"], result["technical"], result["hybrid"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        collect(RSS, CONTROL, aliases=CONTROL, identify=identify)
    evaluate()
