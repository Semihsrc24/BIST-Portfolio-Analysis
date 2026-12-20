"""Learn a news correction on out-of-fold technical forecasts, then freeze it."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax

from package.ensemble import Ensemble, MODEL_PATH
from package.features import training_frame
from package.headlines import symbols_in
from package.hybrid import ARTIFACT, NewsModel, blend, news_features, score_articles
from .train_model import confidence_report, fit_selected, metrics, split
from .train_sentiment import TEXT_PATH, read_archive


def align(frame, scored):
    result = np.zeros((len(frame), 4))
    if scored.empty:
        return result
    by_code = {key: group for key, group in scored.groupby("symbol")}
    for code, indices in frame.groupby("symbol").indices.items():
        group = by_code.get(code.removesuffix(".IS"))
        if group is not None:
            result[indices] = news_features(frame.iloc[indices].date, group)
    return result


def fit_weights(probabilities, news, target, *, direction_only=False):
    available = news[:, 3] > 0
    x = news[available].copy()
    if len(x) < 100:
        raise ValueError("Insufficient dated headlines to fit a fusion model")
    x[:, 3] = 1.
    if direction_only:
        # Headline volume and source coverage vary across providers.
        x[:, 1:] = 0.
    logits = np.log(np.clip(probabilities[available], 1e-12, 1))
    truth = np.eye(3)[np.asarray(target)[available]]

    def objective(flat):
        log_probs = log_softmax(logits + x @ flat.reshape(4, 3), axis=1)
        loss = -np.sum(truth * log_probs) + 10 * (flat @ flat)
        grad = x.T @ (np.exp(log_probs) - truth)
        return loss, grad.ravel() + 20 * flat

    fit = minimize(objective, np.zeros(12), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x.reshape(4, 3)


def compare(frame, price_model, news_model, news):
    technical = price_model.predict_proba(frame)
    x = align(frame, news)
    out = blend(technical, x, news_model.weights)
    y = frame.target.to_numpy()
    mask = x[:, 3] > 0
    result = dict(start=str(frame.date.min().date()), end=str(frame.date.max().date()),
                  rows=len(frame), with_news=int(mask.sum()), coverage=float(mask.mean()),
                  changed=int((out.argmax(axis=1) != technical.argmax(axis=1)).sum()),
                  technical=metrics(y, technical), hybrid=metrics(y, out),
                  confidence_thresholds=confidence_report(y, out))
    if mask.any():
        result["covered_technical"] = metrics(y[mask], technical[mask])
        result["covered_hybrid"] = metrics(y[mask], out[mask])
    return result


def fusion_data(dev, report):
    sentiment = NewsModel.load(TEXT_PATH)
    archive = read_archive()
    archive = archive[archive.tarih >= "2021-01-01"].copy()
    archive["symbol"] = archive.title.map(symbols_in)
    # Ambiguous multi-company articles cannot reliably be attributed.
    archive = archive[archive.symbol.str.len() == 1].explode("symbol")
    news = score_articles(archive[["symbol", "title", "published_at"]].to_dict("records"), sentiment)
    fold_data, probs = [], []
    for fold in report["folds"]:
        train, valid = split(dev, pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"]) + pd.Timedelta(days=1))
        valid = valid[valid.date >= "2021-01-04"]
        if valid.empty:
            continue
        predictor = fit_selected(train, report["decision"], report["temperature"])
        probs.append(predictor.predict_proba(valid))
        fold_data.append(valid)
    oof = pd.concat(fold_data, ignore_index=True)
    x = align(oof, news)
    return sentiment, news, oof, x, np.vstack(probs)


def train():
    report = json.loads(Path("reports/evaluation.json").read_text())
    frame = training_frame(pd.read_csv("data/raw/bist_ohlcv_10y.csv"))
    dev, test = split(frame, pd.Timestamp(report["holdout"]["start"]))
    sentiment, news, oof, x, probs = fusion_data(dev, report)
    sentiment.weights = fit_weights(probs, x, oof.target)
    price_model = fit_selected(dev, report["decision"], report["temperature"])
    historical = test[test.date <= pd.Timestamp("2025-07-01")]
    result = dict(archive_titles=len(news), train_with_news=int((x[:, 3] > 0).sum()),
                  last_training_label=str(oof.target_date.max().date()), weights=sentiment.weights.tolist(),
                  historical=compare(historical, price_model, sentiment, news),
                  technical_sha256=report["model_sha256"])
    sentiment.technical_sha256 = report["model_sha256"]
    sentiment.save(ARTIFACT)
    return result


def evaluate_recent(result, path):
    report = json.loads(Path("reports/evaluation.json").read_text())
    if hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() != result["technical_sha256"]:
        raise ValueError("Frozen price model mismatch")
    model = Ensemble.load(MODEL_PATH)
    sentiment = NewsModel.load(ARTIFACT)
    if sentiment.technical_sha256 != result["technical_sha256"]:
        raise ValueError("Fusion weights do not match the price model")
    recent = pd.read_csv(path).dropna()
    recent = recent[[symbols_in(row.title) == [row.symbol] for row in recent.itertuples()]]
    news = score_articles(recent.to_dict("records"), sentiment)
    result["rss_titles"] = len(news)
    result["rss_symbols"] = news.symbol.nunique()
    result["rss_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name, key in (("recent", "forward"), ("unseen_symbols", "unseen")):
        data = Path(f"data/processed/{name}.csv")
        if data.exists():
            panel = training_frame(pd.read_csv(data))
            panel = panel[panel.date > pd.Timestamp(report["deployment_last_label"])]
            result[key] = compare(panel, model, sentiment, news)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recent-news", type=Path)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    path = Path("reports/hybrid.json")
    result = json.loads(path.read_text()) if args.evaluate_only else train()
    if args.recent_news:
        evaluate_recent(result, args.recent_news)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key in ("historical", "forward", "unseen"):
        if key in result:
            part = result[key]
            print(key, part["rows"], part["with_news"], part["technical"]["accuracy"], part["hybrid"]["accuracy"])
