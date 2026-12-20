from datetime import date
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from package.ensemble import Ensemble
from package.features import FEATURES, features, training_frame
from package.main import app
from package.quality import clean_prices
from package.routers import signals
from package.services import analysis_service as service
from package.symbols import active_codes, fresh_quote, resolve
from scripts.train_model import fit, split


def prices(n=450, symbol="TEST.IS"):
    close = 100 * np.exp(np.random.default_rng(42).normal(0, .03, n).cumsum())
    return pd.DataFrame(dict(symbol=symbol, date=pd.bdate_range("2020-01-01", periods=n),
                             open=close, high=close+1, low=close-1, close=close, volume=1000))


def test_quality_filters():
    data = prices(8)
    data.loc[2, "volume"] = 0
    data.loc[3, "low"] = 999
    data.loc[4, "open"] = np.inf
    data.loc[5, "date"] = pd.NaT
    raw = pd.concat([data, data.iloc[[0]].assign(symbol=" test "), data.iloc[[1]].assign(volume=25)])
    result, counts = clean_prices(raw)
    assert len(result) == 3
    assert counts["conflicting_rows"] == 2 and counts["duplicates"] == 1
    assert all(counts[k] == 1 for k in ("non_finite", "invalid_key", "zero_volume", "invalid_ohlcv"))
    pd.testing.assert_frame_equal(clean_prices(result)[0], result)


def test_lifecycle():
    assert resolve("kozal.is", date(2025, 11, 23)) == "KOZAL"
    assert resolve("kozal", date(2025, 11, 24)) == "TRALT"
    assert active_codes(["KOZAL", "TRALT.IS", "ROYAL", "YGYO"]) == ["TRALT"]
    data = prices(3, "ROYAL.IS")
    data["date"] = pd.date_range("2026-04-16", periods=3)
    clean, report = clean_prices(data)
    assert len(clean) == 1 and report["retired_code"] == 2
    assert not fresh_quote({"symbol": "TEST.IS", "regularMarketTime": 1, "regularMarketVolume": 3}, "TEST")


def test_no_leakage_or_target_across_gaps():
    data = prices()
    partial = features(data.iloc[:300])
    pd.testing.assert_frame_equal(features(data).iloc[:300], partial)
    data.loc[302, "volume"] = 0
    panel = training_frame(pd.concat([data, prices(symbol="OTHER.IS")]))
    assert not ((panel.symbol == "TEST.IS") & (panel.date == data.date[300])).any()
    assert panel.date.max() == data.date.iloc[-6]
    assert set(FEATURES).isdisjoint({"target", "target_date"})
    train, test = split(panel, data.date[350])
    assert train.target_date.max() < test.date.min()


def test_exact_thresholds_and_flat_price():
    data = prices(210)
    data[["open", "high", "low", "close"]] = 100.
    data.loc[204:205, ["open", "high", "low", "close"]] = [[97]*4, [102]*4]
    frame = training_frame(data)
    assert frame.target.tolist()[:3] == [0, 2, 1]
    assert frame.rsi14.iloc[0] == 50


def test_model_and_endpoints(tmp_path, monkeypatch):
    monkeypatch.setenv("BIST_MODEL_VARIANT", "base")
    data = prices()
    frame = training_frame(data)
    model = fit(frame)
    model.temperature = 1.1
    model.class_weights = (1.5, 1., .9)
    path = tmp_path / "test.zip"
    model.save(path)
    loaded = Ensemble.load(path)
    np.testing.assert_allclose(loaded.predict_proba(frame), model.predict_proba(frame))
    assert loaded.class_weights == model.class_weights
    monkeypatch.setattr(service, "MODEL_PATH", path)
    monkeypatch.setattr(service, "fetch_history", lambda ticker: (data, "archive"))
    monkeypatch.setattr(signals, "BIST30_SYMBOLS", ["TEST"])
    service.load_model_assets.cache_clear()
    client = TestClient(app)
    result = client.get("/analyze/test").json()
    first = client.get("/signals/all").json()["signals"][0]
    assert first["buy_probability"] == result["up_probability"]
    assert first["recommendation"] == result["recommendation"]
    assert result["horizon_days"] == 5 and result["source"] == "archive"
    assert sum(result[k + "_probability"] for k in ["up", "sell", "hold"]) == pytest.approx(1, abs=2e-6)
    assert client.get("/analyze/ROYAL").status_code == 404
    assert "TRALT" in client.get("/market/symbols").json()["symbols"]
    service.load_model_assets.cache_clear()


def test_missing_model(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "MODEL_PATH", tmp_path / "missing.zip")
    service.load_model_assets.cache_clear()
    client = TestClient(app)
    for endpoint in ["/signals/all", "/analyze/THYAO"]:
        assert client.get(endpoint).status_code == 503


def test_stale_history_no_automatic_fallback(monkeypatch):
    monkeypatch.delenv("BIST_OFFLINE", raising=False)

    class OldData:
        def history(self, **kwargs):
            return prices().set_index("date")

    monkeypatch.setattr(service.yf, "Ticker", lambda ticker: OldData())
    with pytest.raises(ValueError, match="Güncel"):
        service.fetch_history("THYAO.IS")

def test_expansion_reserves_stocks_and_dates():
    from scripts.expanded_experiment import expand

    raw = prices()
    base = training_frame(raw)
    cutoff = base.target_date.max()
    extra = pd.concat([raw, prices(480, "HELD.IS"), prices(480, "NEW.IS")])
    expanded, report = expand(base, extra, {"HELD.IS"}, cutoff)
    assert report["added_symbols"] == ["NEW.IS"]
    assert expanded.target_date.max() == cutoff
    assert len(expanded) == 2 * len(base)


def test_fusion_independent_of_article_count():
    from scripts.train_hybrid import fit_weights
    from package.hybrid import blend

    scores = np.tile([-.8, 0., .8], 50)
    x = np.column_stack([scores, np.zeros(150), np.ones(150), np.ones(150)])
    p = np.full((150, 3), 1/3)
    weights = fit_weights(p, x, np.tile([0, 1, 2], 50), direction_only=True)
    assert np.all(weights[1:] == 0)
    assert weights[0, 2] > 0
    original = blend(p, x, weights)
    x[:, 2:] = [3., 20.]
    np.testing.assert_allclose(original, blend(p, x, weights))


def test_watchlist_single_fetch(monkeypatch):
    from package.routers import market

    calls = []
    monkeypatch.setattr(market, "_market_cache", None)
    monkeypatch.delenv("BIST_OFFLINE", raising=False)
    monkeypatch.setattr(market, "_fetch_watchlist", lambda: calls.append(1) or [{"symbol": "TEST"}])
    assert market.get_bist30() == market.get_bist30() == [{"symbol": "TEST"}]
    assert len(calls) == 1


def test_daily_change_uses_previous_session(monkeypatch):
    from package.routers import market

    class FakeYahoo:
        status_code = 200

        def get(self, *args, **kwargs):
            return self

        def json(self):
            return {"chart": {"result": [{
                "meta": {"regularMarketPrice": 103, "chartPreviousClose": 50},
                "timestamp": [1700000000, 1700086400],
                "indicators": {"quote": [{"close": [100, 103]}]}
            }]}}

    monkeypatch.delenv("BIST_OFFLINE", raising=False)
    monkeypatch.setattr(market, "_get_yahoo_session", FakeYahoo)
    monkeypatch.setattr(market, "fresh_quote", lambda *args: True)
    assert market.get_stock_detail("THYAO", "1mo")["change_percent"] == 3
