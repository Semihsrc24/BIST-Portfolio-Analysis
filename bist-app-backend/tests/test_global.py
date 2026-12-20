"""Guards against future data, accidental subset selection and metric drift."""
import json
import numpy as np
import pandas as pd
import pytest
from scripts.global_features import rolling_tone, regime_at, hour_data
from package.intraday import REPORT

OUT = REPORT.parent / "global"  # Archived unrestricted experiment


def test_news_strict_cutoff_and_expiry():
    times=pd.to_datetime(["2026-11-02 12:00","2026-11-02 12:01","2026-11-02 13:00","2026-11-02 13:01"])
    news=pd.DataFrame(dict(time=times[:1],score=[-.8]))
    scores=rolling_tone(times,news,1)
    np.testing.assert_allclose(scores[:,1],[np.nan,-.8,-.8,np.nan],equal_nan=True)
    np.testing.assert_allclose(scores[:,0],[0,np.log(2),np.log(2),0])


def test_daily_model_cannot_see_same_day_close():
    bars=pd.DataFrame(dict(symbol=["A","A","B"],time=pd.to_datetime(
        ["2026-11-02 15:00","2026-11-03 15:00","2026-11-04 15:00"]),row=[0,1,2]))
    day=pd.DataFrame(dict(symbol=["A","A"],date=pd.to_datetime(["2026-11-02","2026-11-03"]),signal=[1,2]))
    np.testing.assert_allclose(regime_at(bars,day).signal,[np.nan,1,np.nan],equal_nan=True)


def test_hour_delay(monkeypatch,tmp_path):
    (tmp_path/"hour").mkdir()
    frame=pd.DataFrame({"time":["2026-12-01 11:00:00+03:00","2026-12-01 12:00:00+03:00"],"Close":[100,110]})
    frame.to_csv(tmp_path/"hour/gold.csv.gz",index=False)
    monkeypatch.setattr("scripts.global_features.BASE",tmp_path)
    assert hour_data("gold").gold_h1.first_valid_index()==pd.Timestamp("2026-12-01 13:15")


def test_past_transitions_ignore_next_candle():
    pytest.importorskip("catboost")
    pytest.importorskip("optuna")
    from scripts.global_micro import transitions
    seq=np.ones((60,8))
    ends=np.array([49])
    x=transitions(seq,ends)
    seq[50:]=300
    np.testing.assert_array_equal(x,transitions(seq,ends))
    assert np.isfinite(x).all()


@pytest.mark.parametrize("key",["paired","fresh"])
def test_every_prediction_scored(key):
    if not (OUT/(key+".json")).exists():
        pytest.skip("Requires aggregate results")
    report=json.loads((OUT/(key+".json")).read_text())
    coverage=json.loads((OUT/(key+"_coverage.json")).read_text())
    assert report["rows"]==coverage["rows"]
    if key=="fresh":
        assert report["rows"]==report["previously_seen"]+report["unseen"]["rows"]
    for s in report["scores"].values():
        cm=np.array(s["confusion_matrix"])
        assert cm.sum()==s["rows"]==report["rows"]
        assert cm.trace()==s["correct"]
        assert cm.trace()/cm.sum()==pytest.approx(s["accuracy"])
