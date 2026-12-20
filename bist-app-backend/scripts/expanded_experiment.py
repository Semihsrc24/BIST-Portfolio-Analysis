"""Compare broader price training and a sentiment-only correction on fixed panels."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from package.ensemble import MODEL_PATH
from package.features import training_frame
from package.headlines import symbols_in
from package.hybrid import ARTIFACT, score_articles
from package.quality import clean_prices
from .train_hybrid import fusion_data, fit_weights, compare
from .train_model import fit_selected, split

DATA = Path("data/processed")


def expand(base, extra, reserved, cutoff):
    cleaned, audit = clean_prices(extra)
    selected = cleaned[~cleaned.symbol.isin(set(base.symbol) | reserved) & (cleaned.date <= cutoff)]
    addition = training_frame(selected)
    combined = pd.concat([base, addition], ignore_index=True).sort_values(["date", "symbol"])
    if combined.target_date.max() > cutoff or combined.duplicated(["date", "symbol"]).any():
        raise ValueError("Training panel overlap")
    return combined, dict(audit=audit, added_symbols=sorted(addition.symbol.unique()),
                          eligible_prices=len(selected), base_rows=len(base), added_rows=len(addition),
                          rows=len(combined), cutoff=str(cutoff.date()))


def main():
    config = json.loads(Path("reports/evaluation.json").read_text())
    cutoff = pd.Timestamp(config["deployment_last_label"])
    base = training_frame(pd.read_csv("data/raw/bist_ohlcv_10y.csv"))
    panels = {}
    reserved = set()
    for name in ("recent", "unseen_symbols"):
        panel = training_frame(pd.read_csv(DATA / f"{name}.csv"))
        reserved.update(panel.symbol)
        panels[name] = panel[panel.date > cutoff]
    extra = DATA / "additional.csv"
    frame, report = expand(base, pd.read_csv(extra), reserved, cutoff)
    report["input_sha256"] = hashlib.sha256(extra.read_bytes()).hexdigest()
    print(report)
    dev, _ = split(frame, pd.Timestamp(config["holdout"]["start"]))
    sentiment, _, oof, x, probs = fusion_data(dev, config)
    report["oof_with_news"] = int((x[:, 3] > 0).sum())
    model = fit_selected(frame, config["decision"], config["temperature"])
    folder = MODEL_PATH.parent / "expanded"
    price = folder / MODEL_PATH.name
    model.save(price)
    sentiment.technical_sha256 = hashlib.sha256(price.read_bytes()).hexdigest()
    report["technical_sha256"] = sentiment.technical_sha256
    rss = DATA / "recent_headlines.csv"
    report["rss_sha256"] = hashlib.sha256(rss.read_bytes()).hexdigest()
    recent = pd.read_csv(rss).dropna()
    recent = recent[[symbols_in(r.title) == [r.symbol] for r in recent.itertuples()]]
    news = score_articles(recent.to_dict("records"), sentiment)
    for key in ("full", "direction"):
        sentiment.weights = fit_weights(probs, x, oof.target, direction_only=key == "direction")
        report[key] = {"weights": sentiment.weights.tolist()}
        for name, panel in panels.items():
            result = compare(panel, model, sentiment, news)
            report[key][name] = result
            print(key, name, result["rows"], result["technical"]["accuracy"], result["hybrid"])
    sentiment.save(folder / ARTIFACT.name)
    Path("reports/expanded.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
