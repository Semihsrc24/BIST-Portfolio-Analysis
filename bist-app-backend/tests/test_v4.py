import numpy as np
import pandas as pd

from package import v4


def synthetic_daily(stocks=60, days=320, seed=11):
    rng = np.random.default_rng(seed)
    close = 20.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, (stocks, days)), axis=1))
    open_ = close * (1.0 + rng.normal(0.0, 0.004, (stocks, days)))
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.01, (stocks, days)))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.01, (stocks, days)))
    vol = rng.integers(10_000, 500_000, (stocks, days)).astype(float)
    return dict(open=open_, high=high, low=low, close=close, volume=vol)


def test_v4_features_are_strictly_causal():
    g = synthetic_daily()
    names, before = v4.features(g)
    cut = 260
    edited = {k: v.copy() for k, v in g.items()}
    for k in ("open", "high", "low", "close"):
        edited[k][:, cut + 1:] *= 2.3
    edited["volume"][:, cut + 1:] *= 7.0
    edited["close"][4, cut + 1:] = np.nan
    _, after = v4.features(edited)
    for k in names:
        np.testing.assert_array_equal(before[k][:, :cut + 1], after[k][:, :cut + 1], err_msg=k)


def test_v4_targets_buy_next_open_and_center_excess():
    g = synthetic_daily()
    _, f = v4.features(g)
    y = v4.targets(g, f["log_turnover_20"], h=5)
    assert not y["eligible"][:, :v4.WARMUP_DAYS].any()
    assert not y["eligible"][:, -6:].any()
    s, t = 5, 120
    assert np.isclose(y["fwd"][s, t], g["open"][s, t + 6] / g["open"][s, t + 1] - 1.0)
    ex = np.where(y["filled"], y["excess"], np.nan)
    cols = y["filled"].any(0)
    assert np.allclose(np.nanmean(ex[:, cols], 0), 0.0, atol=1e-12)


def test_v4_partition_purges_boundary_outcomes():
    dates = pd.bdate_range("2022-12-15", "2025-01-20").values.astype("datetime64[D]")
    exit_dates = dates + np.timedelta64(8, "D")
    parts = v4.partition(dates, exit_dates)
    assert (exit_dates[parts["train"]] < np.datetime64(v4.VALID_START)).all()
    assert (dates[parts["valid"]] >= np.datetime64(v4.VALID_START)).all()
    assert (exit_dates[parts["valid"]] < np.datetime64(v4.TEST_START)).all()
    assert (dates[parts["test"]] >= np.datetime64(v4.TEST_START)).all()
    # Boundary rows whose exit crosses into valid/test must be purged (not in either split)
    assert len(parts["train"]) + len(parts["valid"]) + len(parts["test"]) < len(dates)


def test_v4_hysteresis_reduces_turnover_and_charges_zero_when_kept():
    # 4 stocks, 2 rebalance dates (t=0, t=5). Stock 0 drops from rank 1 to rank 2, Stock 1 stays rank 1.
    # With top=1, keep=2: Stock 0 is KEPT on t=5 -> turnover = 0, cost = 0!
    # With top=1, keep=1: Stock 0 is SOLD and Stock 1 BOUGHT -> turnover = 1.0, cost = 2 * side_cost!
    t = np.repeat([0, 5], 4)
    s = np.tile([0, 1, 2, 3], 2)
    dates = np.repeat(np.array(["2025-01-02", "2025-01-09"], dtype="datetime64[D]"), 4)
    rows = dict(t=t, s=s, date=dates, is_liquid=np.ones(8, bool), filled=np.ones(8, bool),
                fwd=np.full(8, 0.01), tick_rt=np.full(8, 0.002))
    scores = np.array([10., 8., 2., 1.,   8., 10., 2., 1.])
    st_buf, _ = v4.backtest_hysteresis(rows, scores, top=1, keep=2, horizon=5, side_cost=0.002)
    st_nobuf, _ = v4.backtest_hysteresis(rows, scores, top=1, keep=1, horizon=5, side_cost=0.002)
    assert len(st_buf) == 2 and len(st_nobuf) == 2
    assert np.isclose(st_buf["turnover"].iloc[1], 0.0) and np.isclose(st_buf["cost"].iloc[1], 0.0)
    assert np.isclose(st_nobuf["turnover"].iloc[1], 1.0) and np.isclose(st_nobuf["cost"].iloc[1], 0.004)
