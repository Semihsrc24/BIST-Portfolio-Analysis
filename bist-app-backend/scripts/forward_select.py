"""Choose decision costs and the ensemble without opening the forward snapshot."""
import hashlib
import json
import numpy as np
from .forward_data import CACHE, OUT, WEIGHTS
from .v2_evaluate import metrics

NAMES = ("tech", "full", "extended", "patch", "fusion")


def combinations(probs):
    if any(not np.isfinite(p).all() or not np.allclose(p.sum(1),1.,atol=1e-5)
           or (p<0).any() for p in probs.values()):
        raise ValueError("Invalid forecasts")
    return {**probs, "nn": (probs["patch"]+probs["fusion"])/2,
            "mix": .5*probs["extended"]+.25*probs["patch"]+.25*probs["fusion"],
            "context": .5*probs["full"]+.5*probs["fusion"]}


def choose(y, probs):
    trials = []
    for name, p in combinations(probs).items():
        for sell in (.85, 1., 1.15):
            for buy in (1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.6):
                weights = [sell, 1., buy]
                m = metrics(y,(p*weights).argmax(1))
                side = m["classes"]["AL"]
                score = .4*m["accuracy"] + .2*m["macro_f1"] + .4*side["f1"]
                ok = min(v["recall"] for v in m["classes"].values())>=.20
                trials.append(dict(name=name,weights=weights,validation=m,score=score,
                                   eligible=ok and side["recall"]>=.60))
    # The deliverable must combine an NLP/financial tree and a temporal network.
    hybrids = [r for r in trials if r["name"] in ("context", "mix")]
    return {"accuracy":max(hybrids,key=lambda r:r["validation"]["accuracy"]),
            "balanced":max((r for r in hybrids if r["eligible"]),key=lambda r:r["score"])}


def fingerprints():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in WEIGHTS.iterdir()
            if p.suffix in (".txt", ".safetensors")}


def main():
    t = np.load(CACHE.parent/"matrix/minute_date.npy")
    y = np.load(CACHE.parent/"matrix/minute_y.npy")
    days = np.unique(t)
    if str(days[-1].astype("datetime64[D]"))!="2026-12-15":
        raise ValueError("Unexpected development cutoff")
    valid = t>=days[-10]
    probs = {k:np.load(CACHE/f"{k}.npy") for k in NAMES}
    policy = dict(train=int((~valid).sum()),validation=int(valid.sum()),
                  valid_from=str(days[-10].astype("datetime64[D]")),
                  valid_to="2026-12-15", sha256=fingerprints(), choices=choose(y[valid],probs))
    for key, row in policy["choices"].items():
        print(key, row["name"],row["weights"],row["validation"]["accuracy"],
              row["validation"]["classes"]["AL"])
    (OUT/"policy.json").write_text(json.dumps(policy,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
