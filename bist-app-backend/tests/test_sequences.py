import numpy as np
import pandas as pd
import pytest

from package.sequence_data import STEPS, SERIES, market_inputs, windows, standardize


def test_external_market_lag_and_no_future_data():
    dates = pd.bdate_range("2021-01-01", periods=51)
    close = pd.Series(np.arange(51.) + 20, index=dates)
    series = {key: close.copy() for key in SERIES}
    reference = market_inputs(series, dates)
    for key, values in series.items():
        values.iloc[-1] = 900.
        if key != "bist":
            values.iloc[-2] = 800.
    altered = market_inputs(series, dates)
    pd.testing.assert_frame_equal(altered.iloc[:-1], reference.iloc[:-1])
    assert reference.bist_1.iloc[-1] == pytest.approx(70 / 69 - 1)
    assert reference.gold_1.iloc[-1] == pytest.approx(69 / 68 - 1)
    assert np.isnan(market_inputs(series, [dates[-1] + pd.Timedelta(days=10)]).usd_1.iloc[0])


def test_windows_use_observed_dates_independently_of_labels():
    dates = pd.bdate_range("2020-01-01", periods=STEPS+4)
    panel = pd.MultiIndex.from_product([["A", "B"], dates], names=["symbol", "date"]).to_frame(index=False)
    target = panel.iloc[[-1]]
    indices = windows(panel, target)
    assert indices.shape == (1, STEPS)
    assert panel.iloc[indices[0]].date.tolist() == list(dates[-STEPS:])
    with pytest.raises(ValueError):
        windows(panel, panel.iloc[[len(dates)+1]])
    with pytest.raises(ValueError):
        windows(panel, target.assign(date=pd.Timestamp("2030-01-01")))


def test_scaler_does_not_fit_to_inference_rows():
    x = np.array([[np.nan, 8., -100], [101., 4., -1.]])
    result = standardize(x, np.array([1., 2., 0.]), np.array([1., 2., 1.]))
    np.testing.assert_array_equal(result, [[0., 3., -6.], [6., 1., -1.]])


def test_temporal_network_shapes_and_reload(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    from package.temporal import MODES, Temporal, COLUMNS
    torch.set_num_threads(2)
    sample = torch.randn((3, STEPS, len(COLUMNS)))
    for mode in MODES:
        model = Temporal(mode).eval()
        output = model(sample)
        assert output.shape == (3, 3)
        path = tmp_path / "net.safetensors"
        save_file(model.state_dict(), path)
        restored = Temporal(mode).eval()
        restored.load_state_dict(load_file(path))
        torch.testing.assert_close(output, restored(sample))
        if mode == "price_gru":
            changed = sample.clone()
            changed[:, :, model.width:] += 100
            torch.testing.assert_close(output, model(changed))

def test_live_context_rejects_unknown_future():
    inputs = {k: pd.Series(index=pd.DatetimeIndex([]), dtype=float) for k in SERIES}
    result = market_inputs(inputs, pd.bdate_range("2026-01-01", periods=4))
    assert result.shape == (4, 21)
    assert result.drop(columns="date").isna().all().all()


def test_new_bundle_and_live_path(monkeypatch):
    from package.v2 import MODEL, DATA
    from package.services import analysis_service as service

    if not (MODEL / "policy.json").exists() or not (DATA / "prices.csv.gz").exists():
        pytest.skip("Requires a trained v2 bundle and local quotes")
    monkeypatch.setenv("BIST_MODEL_VARIANT", "v2")
    monkeypatch.setenv("BIST_OFFLINE", "1")
    service.load_model_assets.cache_clear()
    try:
        row = service.analyze_symbol("THYAO")
        assert row["model_variant"] == "v2"
        assert row["source"] == "archive" and row["horizon_days"] == 5
        assert row["kap"]["report"]["assets"] > 0
        assert sum(row[k+"_probability"] for k in ("sell","hold","up")) == pytest.approx(1., abs=2e-6)
        assert row["recommendation"] in ("SAT","TUT","AL")
    finally:
        service.load_model_assets.cache_clear()


def test_daily_cutoff_and_weekends():
    from package.services.analysis_service import completed_session
    assert completed_session(pd.Timestamp("2026-12-14 18:59")).isoformat() == "2026-12-11"
    assert completed_session(pd.Timestamp("2026-12-14 19:01")).isoformat() == "2026-12-14"
    assert completed_session(pd.Timestamp("2026-12-13 23:00")).isoformat() == "2026-12-11"

def test_market_calibration_only_uses_completed_labels():
    from package.ensemble import market_multiplier, apply_market_multiplier
    panel = pd.DataFrame({"target": [1, 0], "target_date": pd.to_datetime(["2025-10-01", "2026-04-10"])})
    with pytest.raises(ValueError):
        market_multiplier(panel, pd.Timestamp("2026-04-10"), [1/3]*3)
    multiplier = market_multiplier(panel, pd.Timestamp("2026-04-11"), [1/3]*3)
    assert multiplier[0] > multiplier[1] == multiplier[2]
    assert np.isclose(apply_market_multiplier(np.array([[.3, .3, .4]]), multiplier).sum(), 1.)


def test_forward_log_never_shortens_or_extends_horizon():
    from scripts.forward_log import outcome
    dates = pd.bdate_range("2026-12-14", periods=7)
    row = {"symbol": "TEST", "recommendation": "AL"}
    prices = {"TEST.IS": pd.Series([100, 90, 80, 90, 90, 102, 95], index=dates)}
    assert outcome(prices, dates[:5], dates[0], row) == "pending"
    assert outcome(prices, dates, dates[0], row) == "correct"
    assert outcome(prices, dates, dates[0], dict(row, recommendation="SAT")) == "wrong"
    prices["TEST.IS"] = prices["TEST.IS"].drop(dates[3])
    assert outcome(prices, dates, dates[0], row) == "missing"
