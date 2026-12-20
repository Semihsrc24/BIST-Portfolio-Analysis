"""Regression checks for point-in-time information and realistic trade accounting."""
import numpy as np
import pandas as pd
import pytest

from scripts.forward_data import asof
from scripts.forward_select import combinations
from scripts.forward_trees import folds


def test_news_cannot_arrive_simultaneously_or_cross_symbols():
    frame = pd.DataFrame({"time":pd.to_datetime(["2026-12-01","2026-12-02","2026-12-03","2026-12-06"]),
                          "symbol":["A","A","B","A"], "row":range(4)})
    releases = pd.DataFrame({"time":pd.to_datetime(["2026-12-01","2026-12-04"]),
                             "symbol":["A","B"], "tone":[.7,-.3]})
    scores = asof(frame, releases, ["tone"], 3)
    np.testing.assert_allclose(scores.tone, [np.nan, .7, np.nan, np.nan], equal_nan=True)


def test_distinct_expanding_windows():
    date = np.tile(np.arange(60), 2)
    windows = list(folds(date))
    assert [len(train) for train,_ in windows] == [60,80,100]
    for train, valid in windows:
        assert date[train].max() < date[valid].min()
    assert len(np.unique(np.concatenate([valid for _,valid in windows]))) == 60


def test_invalid_probs_rejected():
    with pytest.raises(ValueError):
        combinations({"broken": np.array([[.3,.3,.3]])})


def test_final_policies_require_both_modalities():
    from scripts.forward_select import choose, NAMES
    y = np.tile([0, 1, 2], 10)
    selected = choose(y, {name:np.eye(3)[y] for name in NAMES})
    assert all(v["name"] in {"mix","context"} for v in selected.values())


def test_daily_totals_and_hybrid_inputs():
    import json
    from scripts.forward_data import OUT
    path = OUT/"test_rss.json"
    if not path.exists():
        pytest.skip("Requires a completed forward study")
    data = json.loads(path.read_text())
    for name in ("accuracy","balanced"):
        effects = data["news_effect"][name]
        assert effects["news_subset"]["rows"] == data["coverage"]["sentiment"]
        assert 0 < effects["changed_scores"] <= data["coverage"]["sentiment"]
        daily = list(data["by_day"][name].values())
        assert sum(day["rows"] for day in daily) == data["rows"]
        assert sum(day["correct"] for day in daily) == data["scores"][name]["correct"]


def test_no_fill_and_costs():
    pytest.importorskip("torch")
    from scripts.forward_score import backtest
    frame = pd.DataFrame({"time":pd.to_datetime(["2026-12-01","2026-12-02"]),
                          "entry":[10.,10.], "exit":[10.,50.]})
    trial = backtest(frame,np.array([2,0]),2,5)
    assert trial["trades"]==1
    assert trial["net"]==pytest.approx((.9995/1.0005-1)/2)
    assert trial["max_drawdown"]==trial["net"]
    assert trial["daily_sharpe"] is None


def test_neural_models_use_disjoint_batch_rows():
    torch = pytest.importorskip("torch")
    from package.forward_net import NETWORKS
    torch.set_num_threads(2)
    x = torch.randn(3,50,8)
    for cls in NETWORKS.values():
        net = cls().eval()
        with torch.no_grad():
            scores = net(x)
            assert scores.shape == (3,3)
            torch.testing.assert_close(scores[:1],net(x[:1]),atol=1e-5,rtol=1e-5)


def test_causal_convolutions_and_missing_sentiment():
    torch = pytest.importorskip("torch")
    from package.temporal_hybrid import TemporalHybrid
    net = TemporalHybrid().eval()
    x = torch.randn(2,50,8)
    later = x.clone()
    later[:,25:] += 10
    with torch.no_grad():
        torch.testing.assert_close(net.tcn(x)[:,:25], net.tcn(later)[:,:25])
        scores = net(x,torch.full((2,7),float("nan")))
        assert scores.shape == (2,3)
        assert torch.isfinite(scores).all()
