"""Historical expanding-window simulation with fresh fits on each training prefix."""
import json
import numpy as np
from .forward_data import OUT, history, enrich, study_weights
from .forward_trees import folds, fit_tree
from .forward_score import backtest
from .v2_evaluate import metrics


def main():
    d = enrich(history())
    decisions, indices, results = [], [], []
    for i, (train, valid) in enumerate(folds(d["date"])):
        weights = study_weights(d, train, f"forward_{i}", "full")
        model = fit_tree(d["full"][train], d["y"][train], weights[train])
        pred = model.predict(d["full"][valid], num_threads=4).argmax(1)
        results.append(metrics(d["y"][valid], pred))
        decisions.append(pred)
        indices.append(valid)
        print(results[-1]["accuracy"],flush=True)
    walk = json.loads((OUT / "walk.json").read_text())
    if results != [f["scores"]["full"] for f in walk["folds"]]:
        raise ValueError("Expanding-window refit differs from stored results")
    rows, pred = np.concatenate(indices), np.concatenate(decisions)
    frame = d["frame"].iloc[rows].copy()
    # The stored candle body equals close/open minus one. Use only after predicting.
    frame["entry"] = 1.
    frame["exit"] = 1. + d["seq"][d["idx"][rows]+1,2].astype(float)
    report = dict(metrics=metrics(d["y"][rows],pred),
                  model=[backtest(frame,pred,631,bps) for bps in (0,5,10)],
                  every_bar=[backtest(frame,np.full(len(pred),2),631,bps) for bps in (0,5,10)])
    (OUT / "simulation.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
