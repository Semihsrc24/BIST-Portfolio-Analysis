"""Two-stage challenger. P(move) times P(direction | move), same three labels."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from package.sequence_data import DATA, COLUMNS, PRICE
from .train_model import metrics


def observations(name):
    labels = pd.read_csv(DATA / f"seq_{name}.csv.gz", usecols=["date", "symbol", "target", "target_date"])
    with np.load(DATA / f"seq_{name}.npz") as a:
        if a["columns"].tolist() != COLUMNS:
            raise ValueError("Feature mismatch")
        features = pd.DataFrame(a["x"][a["idx"][:, -1]], columns=COLUMNS)
    return features, labels


def train(x, y):
    outside = y != 1

    def binary(rows, target):
        model = lgb.LGBMClassifier(n_estimators=100, num_leaves=8, max_depth=3, learning_rate=.04,
                                   min_child_samples=100, reg_lambda=5, n_jobs=4, random_state=42,
                                   deterministic=True, force_col_wise=True, verbosity=-1)
        return model.fit(rows, target)

    return binary(x, outside), binary(x[outside], y[outside] == 2)


def forecast(models, features):
    change, direction = [m.predict_proba(features)[:, 1] for m in models]
    return np.column_stack([change * (1 - direction), 1 - change, change * direction])


if __name__ == "__main__":
    train_x, training = observations("train")
    results = {}
    tests = {key: observations(key) for key in ("recent", "unseen_symbols", "control")}
    for key, cols in (("price", PRICE), ("macro", COLUMNS)):
        models = train(train_x[cols], training.target)
        results[key] = {}
        predictions, actual = [], []
        for name, (x, y) in tests.items():
            if training.target_date.max() >= y.date.min():
                raise ValueError("Overlapping labels")
            p = forecast(models, x[cols])
            predictions.append(p)
            actual.append(y.target)
            results[key][name] = metrics(y.target, p)
        results[key]["all"] = metrics(np.concatenate(actual), np.concatenate(predictions))
        print(key, results[key]["all"])
    (DATA.parents[1] / "reports/two_stage.json").write_text(json.dumps(results, indent=2) + "\n")
