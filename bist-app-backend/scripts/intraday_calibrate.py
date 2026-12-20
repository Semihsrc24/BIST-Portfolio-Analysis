"""Exploratory second analysis. Keep the original pre-test decisions intact."""
import hashlib
import json

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from safetensors.torch import load_file

from package.intraday import DATA, MODEL, REPORT, STEPS
from package.v2_net import SequenceModel
from .intraday_train import DEVICE, load, splits, windows
from .v2_evaluate import metrics


def validation_probs(task, rows, policy):
    folder = MODEL / task
    for name, checksum in policy["sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != checksum:
            raise ValueError("A fitted model changed")
    data = load(task, "x")[rows]
    tree = xgb.Booster()
    tree.load_model(folder / "xgb.ubj")
    px = tree.inplace_predict(data)
    pl = lgb.Booster(model_file=str(folder / "lgb.txt")).predict(data, num_threads=4)
    net = SequenceModel(len(STEPS))
    net.load_state_dict(load_file(str(folder / "lstm.safetensors")))
    net.to(DEVICE).eval()
    seq = torch.from_numpy(np.load(DATA / "matrix/seq.npy", allow_pickle=False)).to(DEVICE)
    ends = torch.tensor(load(task, "idx")[rows], dtype=torch.long, device=DEVICE)
    with torch.inference_mode():
        pr = torch.cat([net(windows(seq, batch))[:, :3].softmax(1).cpu()
                        for batch in ends.split(1024)]).numpy()
    return np.stack([px, pl, pr], axis=1)


def tune(y, prob, priors):
    """Compensate for skew while keeping a recall floor for each class."""
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(1), 1.) or min(priors) <= 0:
        raise ValueError("Invalid probabilities or class priors")
    def evaluate(weights):
        m = metrics(y, (prob * weights).argmax(1))
        side = m["classes"]
        eligible = (side["AL"]["recall"] >= .60 and side["SAT"]["recall"] >= .15
                    and side["TUT"]["recall"] >= .15)
        score = .5 * side["AL"]["f1"] + .25 * m["accuracy"] + .25 * m["macro_f1"]
        return dict(weights=weights.tolist(), score=score, eligible=eligible, validation=m)

    def rank(row):
        return row["eligible"], row["score"]

    first = max((evaluate((priors[1] / priors) ** power * [1., 1., boost / 100])
                 for power in (0., .5, 1.) for boost in range(100, 301, 5)), key=rank)
    if first["eligible"]:
        return first
    # If any class disappears, try independent costs before rejecting the policy.
    other = max((evaluate(np.array([sell / 100, 1., buy / 100]))
                 for sell in range(35, 156, 5) for buy in range(50, 301, 5)), key=rank)
    if other["eligible"]:
        return dict(**other, rejected=first)
    return dict(eligible=False, rejected=first, alternative=other)


def views(task, policy, probs, rows):
    p = (probs * np.array(policy["mix"])[None, :, None]).sum(1)
    result = {"selected": p}
    if task == "matched":
        w = policy["fusion"]["daily"]
        result["hybrid"] = p * (1-w) + load(task, "prior")[rows].astype(float) * w
    return result


def calibrate(task):
    policy = json.loads((MODEL / task / "policy.json").read_text())
    dates = load(task, "date")
    train, valid, test = splits(dates, load(task, "end") if task == "matched" else dates)
    y = load(task, "y")
    priors = np.bincount(y[train], minlength=3) / len(train)
    prob = validation_probs(task, valid, policy)
    chosen = {key: tune(y[valid], p, priors)
              for key, p in views(task, policy, prob, valid).items()}
    (MODEL / task / "calibration.json").write_text(json.dumps(chosen, indent=2, allow_nan=False))
    with np.load(DATA / f"{task}_outputs.npz") as results:
        np.testing.assert_array_equal(results["rows"], test)
        for key, p in views(task, policy, results["probas"], test).items():
            choice = chosen[key]
            if not choice["eligible"]:
                print(task, key, "no feasible validation thresholds", flush=True)
                continue
            choice["test"] = metrics(y[test], (p * choice["weights"]).argmax(1))
            print(task, key, choice["eligible"], choice["weights"], choice["test"], flush=True)
    return chosen


if __name__ == "__main__":
    torch.set_num_threads(3)
    report = {task: calibrate(task) for task in ("matched", "minute")}
    (REPORT / "calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False))
