"""Re-estimate the frozen policy on all completed targets. No claimed test score."""
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from package.v2 import MODEL, DATA
from .v2_trees import main as trees, load
from .v2_lstm import main as neural


def run():
    policy = json.loads((MODEL / "policy.json").read_text())
    dst = MODEL / "live"
    dst.mkdir(parents=True,exist_ok=True)
    neural(live=True)
    trees(live=True)
    copyfile(MODEL / "news.json.gz",dst / "news.json.gz")
    for key in policy["sha256"]:
        policy["sha256"][key] = hashlib.sha256((dst/key).read_bytes()).hexdigest()
    policy["trained_until"] = str(np.datetime64(int(load("target_date").max()),"D"))
    policy["training_rows"] = len(load("y"))
    policy["evaluation"] = None
    policy["prices_sha256"] = hashlib.sha256((DATA/"prices.csv.gz").read_bytes()).hexdigest()
    temp = dst/"policy.tmp"
    temp.write_text(json.dumps(policy,indent=2,allow_nan=False))
    temp.replace(dst/"policy.json")
    Path("reports/v2_live.json").write_text(json.dumps(policy,indent=2,allow_nan=False))
    print("Serving",policy["model"],policy["trained_until"],policy["training_rows"])


if __name__=="__main__":
    run()
