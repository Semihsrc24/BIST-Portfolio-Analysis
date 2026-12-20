import numpy as np
import pandas as pd

from package import v3
from package.intraday import N, timeline
from scripts.v3_kap_events import horizon_table
from scripts.v3_train import rank_metrics, trade_score


def synthetic(stocks=31, days=3, seed=4):
    rng = np.random.default_rng(seed)
    T = days * N
    close = 10 * np.exp(np.cumsum(rng.normal(0, .002, (stocks, T)), axis=1))
    open_ = close * (1 + rng.normal(0, .001, (stocks, T)))
    g = dict(open=open_, high=np.maximum(open_, close) * 1.001, low=np.minimum(open_, close) * .999,
             close=close, volume=rng.integers(100, 1000, (stocks, T)).astype(float))
    return g


def test_bist_price_steps():
    assert np.allclose(v3.tick_size([0.5, 19.99, 20, 49.98, 50, 99.95, 100, 250, 500, 1000, 2500, 9000]),
                       [.01, .01, .02, .02, .05, .05, .1, .25, .5, 1., 2.5, 2.5])
    assert np.isclose(v3.side_cost(10.), .0005 + .005 / 10)


def test_targets_stay_in_session_and_buy_next_open():
    g = synthetic()
    y = v3.targets(g)
    slot = np.arange(g["close"].shape[1]) % N
    assert not y["eligible"][:, slot > N - 1 - v3.H].any()
    assert not y["eligible"][:, :v3.WARMUP_DAYS * N].any()
    s, t = 3, v3.WARMUP_DAYS * N + 20
    assert np.isclose(y["fwd"][s, t], g["close"][s, t + v3.H] / g["open"][s, t + 1] - 1)
    ex = np.where(y["filled"], y["excess"], np.nan)
    cols = y["filled"].any(0)
    assert np.allclose(np.nanmean(ex[:, cols], 0), 0, atol=1e-12)


def test_unfilled_entry_is_not_a_target():
    g = synthetic()
    t = v3.WARMUP_DAYS * N + 30
    g["open"][0, t + 1] = g["close"][0, t + 1] = np.nan
    y = v3.targets(g)
    assert y["eligible"][0, t] and not y["filled"][0, t]


def test_features_are_causal():
    g = synthetic()
    names, before = v3.features(g)
    cut = 2 * N + 40
    edited = {k: v.copy() for k, v in g.items()}
    for k in ("open", "high", "low", "close"):
        edited[k][:, cut + 1:] *= 1.7
    edited["volume"][:, cut + 1:] *= 9
    edited["close"][5, cut + 1:] = np.nan
    _, after = v3.features(edited)
    for k in names:
        np.testing.assert_array_equal(before[k][:, :cut + 1], after[k][:, :cut + 1], err_msg=k)


def test_backtest_uses_rebalance_slots_and_zero_for_unfilled():
    t = np.repeat([v3.REBALANCE[0], v3.REBALANCE[0] + 1], 4)
    rows = dict(t=t, slot=t % N, turnover=np.ones(8), filled=np.array([1, 0, 1, 1] * 2, bool),
                fwd=np.array([.01, .5, -.01, .0] * 2), cost=np.full(8, .002))
    strat, bench = v3.backtest(rows, np.array([4, 3, 2, 1] * 2, float), top=2)
    assert list(strat.index) == [v3.REBALANCE[0]]
    assert np.isclose(strat.gross.iloc[0], .005) and np.isclose(strat.cost.iloc[0], .001)
    assert np.isclose(bench.net.iloc[0], (.01 - .01) / 4 - .006 / 4)


def test_backtest_threshold_skips_low_conviction_bars_and_liquid_mask():
    t = np.repeat([v3.REBALANCE[0], v3.REBALANCE[1]], 3)
    rows = dict(t=t, slot=t % N, turnover=np.array([10., 30., 20., 5., np.nan, 15.]),
                filled=np.ones(6, bool), fwd=np.full(6, .01), cost=np.full(6, .001))
    mask = v3.liquid_mask(rows, top=2)
    assert mask.tolist() == [False, True, True, True, False, True]
    strat, _ = v3.backtest(rows, np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.4]), top=2, threshold=0.5)
    assert list(strat.index) == [v3.REBALANCE[1]]


def test_partition_has_no_overlap():
    days = pd.bdate_range("2026-09-25", "2026-12-17").values.astype("datetime64[D]")
    parts = v3.partition(days)
    joined = np.concatenate(list(parts.values()))
    assert len(joined) == len(days) == len(set(joined))
    assert days[parts["valid"]].min() > days[parts["train"]].max()
    assert days[parts["test"]].min() > days[parts["valid"]].max()
    assert days[parts["forward"]].min() > days[parts["test"]].max()


def test_rank_metrics_and_trade_score():
    t = np.repeat([0, 1], 20)
    excess = np.tile(np.linspace(-0.02, 0.02, 20), 2)
    m = rank_metrics(excess, excess, t)
    assert np.isclose(m["ic"], 1.0) and m["accuracy"] == 1.0
    prices = np.array([10., 100.])
    adj = trade_score(np.array([.01, .01]), prices, "net_of_cost")
    assert np.allclose(adj, .01 - 2 * v3.side_cost(prices))


def test_kap_event_entry_is_strictly_after_publication():
    g = synthetic()
    days = pd.bdate_range("2026-11-02", periods=3)
    stamps = timeline(days)
    code_to_i = {"THYAO": 0}
    pub = pd.Timestamp("2026-11-04 11:22:14")
    events = pd.DataFrame([dict(code="THYAO", bar=pub.floor("5min"), time=pub, tone=0.5)])
    df = horizon_table(events, g, stamps, code_to_i, h=6)
    assert len(df) == 1
    bar_idx = stamps.get_loc(pub.floor("5min"))
    # Entry is bar_idx + 1 open (11:25:00), strictly after 11:22:14.
    assert stamps[bar_idx + 1] > pub
    assert np.isclose(df.fwd.iloc[0], g["close"][0, bar_idx + 6] / g["open"][0, bar_idx + 1] - 1)

