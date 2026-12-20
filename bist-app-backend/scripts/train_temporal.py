"""Train and select sequence models without looking at the April-December 2026 test."""
import json
import hashlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from safetensors.torch import save_file
import torch

from package.ensemble import MODEL_PATH
from package.hybrid import blend
from package.sequence_data import COLUMNS, DATA, STEPS, standardize
from package.temporal import FOLDER, MODES, Temporal, probabilities
from .train_hybrid import align, fit_weights
from .train_model import fit_selected, metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 6
TREE = MODEL_PATH.parent / "expanded" / MODEL_PATH.name
PANELS = ("recent", "unseen_symbols", "control")


def load(name):
    frame = pd.read_csv(DATA / f"seq_{name}.csv.gz", parse_dates=["date", "target_date"])
    with np.load(DATA / f"seq_{name}.npz") as a:
        if a["columns"].tolist() != COLUMNS or len(frame) != len(a["idx"]):
            raise ValueError("Rebuild observations with scripts.prepare_sequences")
        return frame, a["x"], a["idx"]


def headlines(name):
    news = pd.read_csv(DATA / f"bert_{name}.csv.gz")
    news["published_at"] = pd.to_datetime(news.published_at, utc=True, format="mixed")
    return news


def tensor(x):
    return torch.as_tensor(x, device=DEVICE)


@torch.inference_mode()
def predict_logits(model, x, indices):
    model.eval()
    return torch.cat([model(x[i]) for i in indices.split(1024)]).cpu().numpy()


def fit_one(name, x, train_idx, y, epochs, valid_idx=None):
    torch.manual_seed(42)
    model = Temporal(name).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.02)
    forecasts = []
    for epoch in range(epochs):
        model.train()
        for group in torch.randperm(len(y), device=DEVICE).split(512):
            logits = model(x[train_idx[group]])
            loss = torch.nn.functional.cross_entropy(logits, y[group], label_smoothing=.03)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        if valid_idx is not None:
            forecasts.append(predict_logits(model, x, valid_idx))
        print(name, epoch + 1, float(loss.detach()), flush=True)
    return model, forecasts


def mixture(parts, target):
    # Weights are nonnegative and sum to one. Shrink toward uniform blending.
    p = np.column_stack([a[np.arange(len(target)), target] for a in parts.values()])
    initial = np.ones(p.shape[1]) / p.shape[1]

    def loss(w):
        return -np.log(np.clip(p @ w, 1e-9, 1)).mean() + .01 * np.square(w - initial).sum()

    fit = minimize(loss, initial, method="SLSQP", bounds=[(0, 1)] * len(initial),
                   constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)], tol=1e-9)
    if not fit.success:
        raise ValueError(fit.message)
    return dict(zip(parts, fit.x.tolist()))


def train():
    torch.set_num_threads(4)
    FOLDER.mkdir(exist_ok=True, parents=True)
    base = json.loads((DATA.parents[1] / "reports/evaluation.json").read_text())
    expanded = json.loads((DATA.parents[1] / "reports/expanded.json").read_text())
    if hashlib.sha256(TREE.read_bytes()).hexdigest() != expanded["technical_sha256"]:
        raise ValueError("Rebuild the expanded model first")
    frame, x, idx = load("train")
    if frame.target_date.max() > pd.Timestamp(expanded["cutoff"]):
        raise ValueError("Future training labels")
    train_mask = (frame.target_date < "2024-06-12").to_numpy()
    valid_mask = ((frame.date >= "2024-06-12") & (frame.date < "2025-07-01")
                  & ~frame.symbol.isin(expanded["added_symbols"])).to_numpy()
    dev, valid = frame[train_mask], frame[valid_mask]
    print(DEVICE, "train", len(dev), "valid", len(valid), flush=True)
    if dev.target_date.max() >= valid.date.min():
        raise ValueError("Labels overlap validation")
    y = valid.target.to_numpy()
    tree = fit_selected(dev, base["decision"], base["temperature"]).predict_proba(valid)
    prior = np.bincount(dev.target) / len(dev)
    train_x = x[idx[train_mask, -1]]
    features = tensor(standardize(x, np.nanmean(train_x, 0), np.nanstd(train_x, 0).clip(1e-6)))
    logits, epochs = {}, {}
    validation = {"train_rows": len(dev), "last_train_target": str(dev.target_date.max().date()),
                  "start": str(valid.date.min().date()), "end": str(valid.date.max().date()),
                  "rows": len(y), "tree": metrics(y, tree)}
    for name in MODES:
        _, candidates = fit_one(name, features, tensor(idx[train_mask]), tensor(dev.target.to_numpy()),
                                EPOCHS, tensor(idx[valid_mask]))
        losses = [metrics(y, probabilities(z, valid, prior, 0))["log_loss"] for z in candidates]
        best = int(np.argmin(losses))
        logits[name], epochs[name] = candidates[best], best + 1
        validation[name + "_losses"] = losses

    options = []
    for power in (0., .5, 1.):
        parts = {"tree": tree}
        parts.update({k: probabilities(z, valid, prior, power) for k, z in logits.items()})
        weights = mixture(parts, y)
        p = sum(parts[k] * w for k, w in weights.items())
        options.append((metrics(y, p)["log_loss"], power, weights, p, parts))
    _, power, weights, p, parts = min(options, key=lambda row: row[0])
    validation.update({k: metrics(y, v) for k, v in parts.items()})
    validation["mixture"] = metrics(y, p)
    news = align(valid, headlines("historical"))
    coef = fit_weights(p, news, y, direction_only=True)
    tree_coef = fit_weights(tree, news, y, direction_only=True)
    validation["news_rows"] = int((news[:, 3] > 0).sum())
    validation["fusion_fit"] = metrics(y, blend(p, news, coef))
    print("selected", epochs, weights, power, coef[0], flush=True)

    full = x[idx[:, -1]]
    mean, std = np.nanmean(full, 0), np.nanstd(full, 0).clip(1e-6)
    features = tensor(standardize(x, mean, std))
    for name in MODES:
        net, _ = fit_one(name, features, tensor(idx), tensor(frame.target.to_numpy()), epochs[name])
        save_file(net.cpu().state_dict(), FOLDER / f"{name}.safetensors")
    meta = dict(columns=COLUMNS, steps=STEPS, epochs=epochs, power=power, mixture=weights,
                mean=mean.tolist(), std=std.tolist(), prior=(np.bincount(frame.target) / len(frame)).tolist(),
                news_weights=coef.tolist(), tree_news_weights=tree_coef.tolist(),
                technical_sha256=expanded["technical_sha256"],
                bert_sha256=hashlib.sha256((FOLDER.parent / "bert/classifier.safetensors").read_bytes()).hexdigest(),
                cutoff=expanded["cutoff"], train_rows=len(frame), device=DEVICE)
    (FOLDER / "config.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    report = {k: v for k, v in meta.items() if k not in ("mean", "std")}
    report["validation"] = validation
    (DATA.parents[1] / "reports/sequence_fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    train()
