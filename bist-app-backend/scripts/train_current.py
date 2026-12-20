"""Fit a live candidate after scoring. No evaluation rows from this refit."""
from pathlib import Path
import hashlib
import json
import pandas as pd

from package.ensemble import MODEL_PATH, market_multiplier
from package.features import training_frame
from package.sequence_data import DATA
from .train_model import fit_selected


def train():
    directory = MODEL_PATH.parent / "current"
    archive = DATA / "current/prices.csv.gz"
    raw = pd.read_csv(archive)
    audit = json.loads(Path("reports/current.json").read_text())
    if raw.date.max() != audit["latest"] or len(raw) != audit["audit"]["clean_rows"]:
        raise ValueError("Current archive does not match the audit")
    config = json.loads(Path("reports/evaluation.json").read_text())
    pretrained = json.loads(Path("reports/sequence_fit.json").read_text())
    frame = training_frame(raw)
    model = fit_selected(frame, config["decision"], config["temperature"])
    path = directory / MODEL_PATH.name
    model.save(path)
    start = frame.target_date.max() + pd.Timedelta(days=1)
    multiplier = market_multiplier(frame, start, model.prior)
    result = dict(multiplier=multiplier.tolist(), through=str(frame.target_date.max().date()), last_forecast_date=str(frame.date.max().date()),
                  training=len(frame), symbols=frame.symbol.nunique(), evaluation=None,
                  technical_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  bert_sha256=pretrained["bert_sha256"], news_weights=pretrained["tree_news_weights"],
                  archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    for target in (directory / "config.json", Path("reports/current_fit.json")):
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    train()
