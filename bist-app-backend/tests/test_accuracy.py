import numpy as np
import pandas as pd

from package.features import BASE_FEATURES, FEATURES
from package.ensemble import Ensemble
from scripts.market_experiment import context_features
from scripts.train_model import confidence_report, fit


def test_empty_confidence_band_is_not_success():
    actual = np.array([0, 2, 1])
    probabilities = np.array([[.65, .15, .20], [.05, .64, .31], [.30, .40, .30]])
    rows = {row["threshold"]: row for row in confidence_report(actual, probabilities)}
    assert rows[.7]["accuracy"] is None and rows[.7]["selected"] == 0
    assert rows[.65]["coverage"] == 1 / 3 and rows[.65]["accuracy"] == 1
    assert rows[.6]["accuracy"] == .5 and rows[.6]["predicted_counts"] == [1, 1, 0]


def test_equities_never_see_same_day_fx_close():
    days = pd.bdate_range("2024-01-01", periods=35)
    frame = pd.DataFrame({"date": days, "return_1d": 0, "return_5d": 0, "return_20d": 0})
    fx = pd.DataFrame({"Date": days, "Close": np.arange(35) + 30.})
    index = fx.copy()
    base = context_features(frame, index, fx)
    fx.loc[30:, "Close"] = 1000
    changed = context_features(frame, index, fx)
    pd.testing.assert_frame_equal(base.iloc[:31], changed.iloc[:31])
    assert base.fx_1d.iloc[31] != changed.fx_1d.iloc[31]


def test_previous_feature_contract_and_default_argmax(tmp_path):
    x = pd.DataFrame(np.random.default_rng(42).normal(size=(600, len(FEATURES))), columns=FEATURES)
    x["target"] = np.arange(len(x)) % 3
    model = fit(x, "original")
    path = tmp_path / "previous.zip"
    model.save(path)
    restored = Ensemble.load(path)
    prob = restored.predict_proba(x[BASE_FEATURES])
    np.testing.assert_allclose(prob, model.predict_proba(x))
    np.testing.assert_array_equal(restored.decide(prob), prob.argmax(axis=1))
