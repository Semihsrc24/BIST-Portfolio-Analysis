from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from package import fundamentals as kap
from package.schemas import KapSnapshot
from scripts.parse_kap import parse, ratios
from scripts.train_kap import fit, uncertainty


def statements():
    frame = pd.DataFrame(dict(symbol=["A"] * 4, id=[11, 12, 13, 14], year=2026,
                              quarter=[1, 2, 2, 1], consolidated=[True, False, True, True],
                              published=pd.to_datetime(["2026-04-03", "2026-07-03", "2026-07-05", "2026-07-06"]),
                              unit="TL", assets=10., liabilities=6., equity=4., profit=1.))
    return ratios(frame)


def events():
    return pd.DataFrame(dict(symbol=["A", "A", "A"], id=[1, 2, 3],
                             published=pd.to_datetime(["2026-06-07", "2026-07-06", "2026-07-07"]),
                             title=["Yeni İş İlişkisi", "Geri Alım", "Sermaye Artırımı"], tone=[.4, -.2, -.9]))


def test_reports_start_next_day_and_do_not_regress():
    dates = ["2026-07-07", "2026-07-03", "2026-07-04", "2026-07-05", "2026-07-06", "2027-02-01"]
    matches = kap.asof_statements(dates, statements())
    assert matches.report_id.iloc[:5].tolist() == [13, 11, 12, 12, 13]
    assert pd.isna(matches.report_id.iloc[-1])


def test_calendar_windows():
    result = kap.event_features(["2026-07-07", "2026-07-08"], events())
    assert result.count30.tolist() == [2, 2]
    assert result.count7.tolist() == [1, 2]
    assert result.contract.tolist() == [1, 0]
    assert result.capital.tolist() == [0, 1]
    assert result.tone30.tolist() == pytest.approx([.1, -.55])


def test_missing_factors_leave_forecast_unchanged():
    prices = pd.DataFrame({"symbol": ["B", "A"], "date": ["2026-07-07", "2026-07-07"]})
    features = kap.factor_frame(prices, statements(), events())
    assert features.count30.tolist() == [0, 2]
    assert pd.isna(features.report_id.iloc[0])
    p = np.array([[.4, .3, .3]])
    params = dict(columns=kap.FEATURES, weights=np.ones((len(kap.FEATURES), 3)))
    np.testing.assert_allclose(kap.combine(p, features.iloc[:1], params), p)


def test_ratios_invalid_denominators_are_unknown():
    frame = ratios(pd.DataFrame([dict(assets=100, equity=-5, liabilities=105, current_assets=80,
                                      current_liabilities=0, revenue=0, previous_revenue=50, profit=-2)]))
    assert frame[["current_ratio", "net_margin", "liability_equity"]].isna().all().all()
    assert frame.sales_growth.item() == -1


def test_bank_sums_and_balance_validation():
    def field(tag, values):
        return ('taxonomy-field-name">ifrs-full_' + tag + '|' + ''.join(
            f'<td class="taxonomy-context-value"><span title="{v}"></span></td>' for v in values))
    item = SimpleNamespace(id=44, symbol="A", year=2026, period=2, published="2026-07-05T10:00:00")
    raw = ('"ftNiteligi":"CS","decimalDegree":"1000TL","publishDate":"2026.07.05 10:00:00",'
           '"disclosureId":"x","disclosureIndex":44' + field("Assets", [60, 40, 100, 50, 30, 80])
           + field("Equity", [15, 5, 20, 4, 2, 6]) + field("ProfitLoss", [7, 3, 1, 2]))
    result = parse(raw + field("EquityAndLiabilities", [60, 40, 100, 50, 30, 80]), item)
    assert result["liabilities"] == 80
    assert result["previous_assets"] == 80
    assert result["profit"] == 7
    with pytest.raises(ValueError, match="balance mismatch"):
        parse(raw + field("EquityAndLiabilities", [50, 30, 80, 50, 30, 80]), item)


def test_inference_opt_in_and_expiration(monkeypatch):
    event_weights = np.zeros((len(kap.FEATURES) + 12, 3))
    event_weights[kap.FEATURES.index("count30"), 2] = .2
    weights = dict(version=1, columns=kap.FEATURES, event_weights=event_weights,
                   trained_through="2026-07-07", valid_until="2026-07-10")
    monkeypatch.setattr(kap, "assets", lambda: (statements(), events(), weights))
    p = np.array([.4, .3, .3])
    for date, enabled in [("2026-07-06", True), ("2026-07-11", True), ("2026-07-07", False)]:
        forecast, snapshot = kap.lookup("A", date, p, enabled)
        assert not snapshot["applied"]
        np.testing.assert_allclose(forecast, p)
    forecast, snapshot = kap.lookup("A", "2026-07-07", p, True)
    parsed = KapSnapshot(**snapshot)
    assert parsed.applied and parsed.report.id == 13
    assert [r.id for r in parsed.releases] == [1, 2]
    assert forecast[2] > p[2] and forecast.sum() == pytest.approx(1)


def test_common_daily_component_removed():
    history = pd.DataFrame(dict(date=[1, 1, 2, 2], target_date=pd.to_datetime(["2026-07-01"] * 4),
                                target=[1, 1, 2, 2]))
    features = pd.DataFrame(dict(count30=[0, 3, 5, 10]))
    weights = fit(history, features, ["count30"])
    np.testing.assert_allclose(weights["weights"], 0)


def test_bootstrap_resamples_whole_days_and_compares_same_dates():
    frame = pd.DataFrame(dict(date=np.repeat(pd.date_range("2026-05-01", periods=20), 2), target=[0, 1] * 20))
    constant = np.tile([.6, .3, .1], (len(frame), 1))
    perfect = np.eye(3)[frame.target]
    results = uncertainty(frame, dict(previous=constant, new=perfect), samples=100)
    assert results["days"] == 20
    assert results["estimates"]["new"]["difference"] == [.5, .5]
    assert results["estimates"]["previous"]["accuracy"] == [.5, .5]


def test_market_features_cannot_see_next_prices():
    from scripts.breadth import observations
    dates = pd.date_range("2026-01-01", periods=100)
    data = pd.DataFrame(dict(date=np.repeat(dates, 2), symbol=["A", "B"] * 100, volume=10,
                             close=100 + np.random.default_rng(20).normal(size=200)))
    past = observations(data)[0]
    data.loc[data.date > dates[80], "close"] *= 10
    later = observations(data)[0]
    pd.testing.assert_frame_equal(past.iloc[:81], later.iloc[:81])


def test_calibration_correction_and_probability_sum():
    from scripts.calibrate import fit as calibrate, update
    x = np.ones((30, 1))
    prior = np.tile([.3, .4, .3], (30, 1))
    weights = calibrate(x, prior, np.array([0, 1, 2, 2, 2] * 6), 10)
    p = update(prior, x, weights)
    assert np.all(p[:, 2] > prior[:, 2])
    np.testing.assert_allclose(p.sum(axis=1), np.ones(30))


def test_rate_limit_respects_retry_after(monkeypatch):
    from scripts import collect_kap
    monkeypatch.setattr(collect_kap.time, "time", lambda: 0.)
    assert collect_kap.backoff("15", 0) == 90
    assert collect_kap.backoff("240", 1) == 240
    assert collect_kap.backoff("Thu, 01 Jan 1970 00:10:00 GMT", 1) == 600
    assert collect_kap.backoff("invalid", 1) == 180


def test_serving_matches_two_stage_experiment(monkeypatch):
    from package.features import features
    rng = np.random.default_rng(22)
    close = rng.uniform(9, 11, size=250)
    frame = features(pd.DataFrame(dict(date=pd.date_range(end="2026-07-07", periods=250),
                                      open=10., high=12., low=8., close=close, volume=10.)))
    past = frame.tail(1).copy()
    prior = np.array([.3, .4, .3])
    hybrid = np.array([.29, .4, .31])
    past[kap.CLASSES] = hybrid
    xx = kap.inputs(past)
    events_x = kap.kap_inputs(kap.factor_frame(past.assign(symbol="A"), statements(), events()))
    weights = dict(version=1, columns=kap.FEATURES, trained_through="2026-07-07", valid_until="2026-07-10",
                   weights=rng.normal(size=(xx.shape[1], 3)) * .05,
                   event_weights=rng.normal(size=(events_x.shape[1], 3)) * .05)
    monkeypatch.setattr(kap, "assets", lambda: (statements(), events(), weights))
    expected = kap.update(hybrid[None, :], xx, weights["weights"])
    expected = kap.update(expected, events_x, weights["event_weights"])
    price, calibrated, enabled = kap.calibrate_live(frame, prior, hybrid)
    assert enabled and not np.allclose(price, calibrated)
    actual, meta = kap.lookup("A", frame.date.iloc[-1], calibrated, enabled)
    assert meta["applied"]
    np.testing.assert_allclose(actual, expected[0])
    assert kap.lookup("UNKNOWN", "2026-07-07", prior, True)[1] is None
    assert not kap.calibrate_live(frame.iloc[:-1], prior, hybrid)[2]


def test_offline_screen_data_without_live_calls(monkeypatch):
    from package import replay
    from package.routers import market, news

    monkeypatch.setenv("BIST_OFFLINE", "1")
    prices = pd.DataFrame(dict(date=pd.date_range("2026-07-03", periods=5), open=10, high=12, low=9,
                               close=[10, 11, 11, 10, 11]))
    monkeypatch.setattr(replay, "archive", lambda: {"THYAO.IS": prices})
    monkeypatch.setattr(replay, "assets", lambda: (statements(), events().assign(symbol="THYAO.IS"), None))
    monkeypatch.setattr(market, "_get_yahoo_session", lambda: pytest.fail("Network request"))
    monkeypatch.setattr(news, "latest", lambda *_: pytest.fail("Live feed request"))
    rows = market.get_bist30()
    assert len(rows) == 1 and rows[0]["source"] == "archive"
    assert rows[0]["change_percent"] == 10
    daily = market.get_stock_detail("THYAO", "1d")
    assert [r["close"] for r in daily["chart"]] == [10, 11]
    articles = news.get_stock_news("THYAO")
    assert len(articles) == 2 and articles[0]["url"].endswith("/2")
    assert articles == news.get_bist30_news()
