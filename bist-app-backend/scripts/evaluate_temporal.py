"""Score the saved models on every stock-day. Report dates in blocks for uncertainty."""
import json
import hashlib
import numpy as np
import pandas as pd
import torch

from package.ensemble import Ensemble
from package.hybrid import ARTIFACT, NewsModel, blend, score_articles
from package.headlines import symbols_in
from package.sequence_data import DATA, COLUMNS, standardize
from package.temporal import FOLDER, Predictor, probabilities
from .control_panel import identify
from .train_hybrid import align
from .train_model import metrics
from .train_temporal import TREE, PANELS, headlines, load, predict_logits

REPORTS = DATA.parents[1] / "reports"


def block_interval(frame, hits, reference, block=10):
    """Pair stock-days by date, then resample blocks of consecutive market days."""
    by_date = pd.DataFrame(dict(date=frame.date.to_numpy(), hits=hits.astype(int),
                                delta=hits.astype(int) - reference.astype(int), size=1)).groupby("date").sum()
    days = len(by_date)
    starts = np.random.default_rng(42).integers(0, days, (2000, (days + block - 1) // block))
    sample = (starts[:, :, None] + np.arange(block)) % days
    sums = by_date.to_numpy()[sample.reshape(2000, -1)[:, :days]].sum(axis=1)
    return dict(block=block, dates=days, draws=len(sums),
                accuracy_95=np.quantile(sums[:, 0] / sums[:, 2], [.025, .975]).tolist(),
                delta_vs_old_hybrid_95=np.quantile(sums[:, 1] / sums[:, 2], [.025, .975]).tolist())


def summarize(frame, parts):
    y = frame.target.to_numpy()
    report = dict(rows=len(frame), with_news=int(frame.coverage.sum()),
                  start=str(frame.date.min().date()), end=str(frame.date.max().date()),
                  last_label=str(frame.target_date.max().date()),
                  hold_accuracy=float((y == 1).mean()))
    for key, p in parts.items():
        if len(p) != len(y) or not np.allclose(p.sum(1), 1., atol=1e-5):
            raise ValueError("Invalid probability panel")
        values = p.astype(float)
        report[key] = dict(correct=int((p.argmax(1) == y).sum()),
                           **metrics(y, values / values.sum(1)[:, None]))
    report["paired"] = block_interval(frame, parts["deep_hybrid"].argmax(1) == y,
                                      parts["old_hybrid"].argmax(1) == y)
    return report


def evaluate():
    torch.set_num_threads(4)
    sequence = Predictor()
    meta = sequence.meta
    if hashlib.sha256(TREE.read_bytes()).hexdigest() != meta["technical_sha256"]:
        raise ValueError("Price model mismatch")
    tree = Ensemble.load(TREE)
    old = NewsModel.load(TREE.parent / ARTIFACT.name)
    results, groups, frames = {}, {}, []
    for name in PANELS:
        frame, x, idx = load(name)
        if frame.date.min() <= pd.Timestamp(meta["cutoff"]):
            raise ValueError("Test occurs before training cutoff")
        parts = {"tree": tree.predict_proba(frame)}
        source = "control" if name == "control" else "recent"
        match = identify if source == "control" else symbols_in
        titles = pd.read_csv(DATA / f"{source}_headlines.csv").dropna()
        titles = titles[[match(r.title) == [r.symbol] for r in titles.itertuples()]]
        old_scores = align(frame, score_articles(titles.to_dict("records"), old))
        parts["old_hybrid"] = blend(parts["tree"], old_scores, old.weights)
        z = standardize(x, np.asarray(meta["mean"]), np.asarray(meta["std"]))
        for key, model in sequence.models.items():
            logits = predict_logits(model, torch.from_numpy(z), torch.from_numpy(idx))
            parts[key] = probabilities(logits, frame, meta["prior"], meta["power"])
        news = align(frame, headlines(source))
        if not np.array_equal(news[:, 3], old_scores[:, 3]):
            raise ValueError("News counts differ across sentiment models")
        frame["coverage"] = news[:, 3] > 0
        mix = sum(parts[k] * w for k, w in meta["mixture"].items())
        parts["tree_bert"] = blend(parts["tree"], news, np.asarray(meta["tree_news_weights"]))
        parts["deep_price"] = mix
        parts["deep_hybrid"] = blend(mix, news, sequence.weights)
        # Check the same path used by the API, including the saved scaler.
        history = pd.DataFrame(x[idx[0]], columns=COLUMNS)
        if not np.allclose(sequence.predict(history, parts["tree"][:1]), mix[:1], atol=1e-5):
            raise ValueError("Serving and batch predictions differ")
        results[name] = summarize(frame, parts)
        frames.append(frame)
        for key, part in parts.items():
            groups.setdefault(key, []).append(part)
        if name != "recent":
            result = summarize(pd.concat(frames, ignore_index=True),
                               {k: np.concatenate(v) for k, v in groups.items()})
            results["watchlist" if name == "unseen_symbols" else "all"] = result
        print(name, {k: round(results[name][k]["accuracy"], 4) for k in parts}, flush=True)
    for key in ("watchlist", "all"):
        print(key, results[key]["rows"], {k: round(results[key][k]["accuracy"], 4) for k in groups})
    results["model_config_sha256"] = hashlib.sha256((FOLDER / "config.json").read_bytes()).hexdigest()
    (REPORTS / "deep.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    evaluate()
