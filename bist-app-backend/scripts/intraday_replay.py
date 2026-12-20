"""Reproduce a holdout decision from raw historical bars and frozen model files."""
import argparse
import hashlib
import json
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from safetensors.torch import load_file

from package.intraday import DATA, MODEL, REPORT, STEPS, clean, features, timeline
from package.v2 import DATA as DAILY, LABELS
from package.v2_net import SequenceModel
from .intraday_train import windows


def replay(task, symbol, date, time):
    if not re.fullmatch("[A-Z0-9]{3,7}", symbol):
        raise ValueError("Use a BIST symbol without the .IS suffix")
    audit = json.loads((REPORT / "audit.json").read_text())
    folder = MODEL / task
    policy = json.loads((folder / "policy.json").read_text())
    for name, digest in policy["sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Model checksum mismatch")
    snapshot = DATA / "quotes" / audit["snapshot"]
    day = pd.DatetimeIndex([pd.Timestamp(date)])
    start = pd.Timestamp(f"{date} {time}")
    if task == "matched" and time != "17:55":
        raise ValueError("Use the 17:55 bar for the daily comparison")
    raw = pd.read_csv(snapshot / (symbol + ".csv.gz"))
    bars, _ = clean(raw, symbol, day)
    # Discard later bars even though the historical file contains the whole day.
    aligned = bars.loc[:start].reindex(timeline(day))
    i = aligned.index.get_loc(start)
    x, seq, ok = features(aligned)
    if not ok[i] or list(x.columns) != policy["columns"] or STEPS != policy["net"]["sequence"]:
        raise ValueError("Incomplete window or incompatible feature order")
    xb = x.iloc[[i]].to_numpy(np.float32)
    booster = xgb.Booster()
    booster.load_model(folder / "xgb.ubj")
    px = booster.inplace_predict(xb)[0]
    pl = lgb.Booster(model_file=str(folder / "lgb.txt")).predict(xb, num_threads=1)[0]
    torch.set_num_threads(2)
    net = SequenceModel(len(STEPS))
    net.load_state_dict(load_file(str(folder / "lstm.safetensors")))
    net.eval()
    with torch.inference_mode():
        logits = net(windows(torch.from_numpy(seq), torch.tensor([i])))
        pr = logits[0, :3].softmax(0).numpy()
    p = np.asarray(policy["mix"]) @ np.stack([px, pl, pr])
    decision = int((p * [1, 1, policy["buy_weight"]]).argmax())
    # Consult archived results only after inference.
    frame = pd.read_csv(DATA / (task + "_predictions.csv.gz"))
    key = (frame.symbol == symbol + ".IS") & (frame.date == date)
    if task == "minute":
        key &= (frame.bar_start == str(start))
    if key.sum() != 1:
        raise ValueError("No unique holdout row for this symbol and bar")
    row = frame.loc[key].iloc[0]
    cols = ["sell", "hold", "buy"]
    np.testing.assert_allclose(p, row[cols].to_numpy(float), atol=1e-5, rtol=0)
    if int(row.predicted) != decision:
        raise ValueError("Archived decision differs")
    result = dict(symbol=symbol, bar_start=str(start), task=task, prediction=LABELS[decision],
                  actual=LABELS[int(row.actual)], probabilities=dict(zip(LABELS, p.tolist())))
    calibration_path = folder / "calibration.json"
    costs = json.loads(calibration_path.read_text()) if calibration_path.exists() else {}
    if costs.get("selected", {}).get("eligible"):
        result["buy_focused"] = LABELS[int((p * costs["selected"]["weights"]).argmax())]
    if task == "matched":
        prior = pd.read_csv(DAILY / "predictions.csv.gz")
        daily = prior.loc[(prior.symbol == symbol + ".IS") & (prior.date == date)].iloc[0]
        fusion = policy["fusion"]
        w = fusion["daily"]
        scores = w * daily[cols].to_numpy(np.float32).astype(float) + (1-w) * p
        hybrid = int((scores * [1, 1, fusion["buy_weight"]]).argmax())
        if hybrid != row.hybrid or daily.predicted != row.daily:
            raise ValueError("Archived daily comparison differs")
        result.update(daily=LABELS[int(row.daily)], hybrid=LABELS[hybrid])
        if costs.get("hybrid", {}).get("eligible"):
            result["hybrid_buy_focused"] = LABELS[int((scores * costs["hybrid"]["weights"]).argmax())]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["matched", "minute"], default="matched")
    parser.add_argument("--symbol", default="THYAO")
    parser.add_argument("--date", default="2026-12-01")
    parser.add_argument("--time", help="Istanbul time at start of bar")
    args = parser.parse_args()
    time = args.time or ("17:55" if args.task == "matched" else "17:50")
    print(json.dumps(replay(args.task, args.symbol, args.date, time), indent=2))
