import numpy as np
import pandas as pd
import pytest

from package.v2 import COLUMNS, outcomes, signals, inputs_ok, check_labels
from scripts.v2_evaluate import metrics, select
from scripts.v2_news import clean
from scripts.v2_prepare import cleaned


def sample(n=220):
    close = np.arange(n) / 50 + 100
    return pd.DataFrame(dict(symbol="TEST.IS", date=pd.bdate_range("2018-05-01",periods=n),
                             open=close,high=close+1,low=close-1,close=close,volume=500))


def test_direction_labels_and_missing_intermediate_quote():
    series = pd.Series([100.,100.,100.,100.,100.,97.,102.,100.,100.,100.])
    target,_ = outcomes(series)
    assert target.iloc[:3].tolist()==[0,2,1]
    check_labels(series,np.array([0,1,2]),np.array([0,2,1]))
    with pytest.raises(ValueError):
        check_labels(series,np.array([0]),np.array([2]))
    assert target.tail(5).isna().all()
    series.iloc[3] = np.nan
    assert outcomes(series)[0].iloc[:4].isna().all()


def test_causal_inputs_and_required_continuity():
    bars = sample().set_index("date")
    before = signals(bars)
    bars.iloc[-1,bars.columns.get_loc("close")] *= 3
    after = signals(bars)
    pd.testing.assert_frame_equal(before[COLUMNS].iloc[:-1],after[COLUMNS].iloc[:-1])
    assert inputs_ok(before).iloc[-1]
    bars.iloc[-22,bars.columns.get_loc("close")] = np.nan
    assert not inputs_ok(signals(bars)).iloc[-1]


def test_quarantine_conflicts_and_extreme_quotes():
    frame = sample(10)
    frame.loc[2,["open","high","low","close"]] *= 100
    frame = pd.concat([frame,frame.iloc[[5]],frame.iloc[[7]].assign(volume=300)])
    result,counts = cleaned(frame)
    assert counts["duplicates"]==1
    assert counts["conflicting_rows"]==2
    assert counts["extreme_or_weekend"]==2
    assert not result.duplicated(["symbol","date"]).any()


def test_sentiment_no_future_label_cleaning():
    df = pd.DataFrame(dict(tarih=["2019-01-01"]*5+["2021-01-03","2021-01-04"],
                           saat="09:00:00",konu=["zarar","zarar","yeni sözleşme","yeni sözleşme",None,
                                               "yeni sözleşme","satış"],
                           label=["Pozitif","Negatif","Pozitif","Pozitif",None,"Negatif","Nötr"]))
    train,valid,_,audit=clean(df)
    assert train.title.tolist()==["yeni sözleşme"]
    assert valid.title.tolist()==["satış"]
    assert audit["invalid"]==1 and audit["conflicting_training_rows"]==2


def test_buy_metrics_and_policy_use_all_rows():
    truth=np.array([2,2,1,0,0])
    predicted=np.array([2,1,2,0,2])
    scores=metrics(truth,predicted)
    assert scores["classes"]["AL"]["precision"] == pytest.approx(1/3)
    assert scores["classes"]["AL"]["recall"]==.5
    assert scores["classes"]["AL"]["f1"]==.4
    best,options=select(truth,dict(test=np.eye(3)[predicted]))
    assert best["rows"]==len(truth) and all(r["rows"]==len(truth) for r in options)


def test_time_partitions_purge_overlapping_labels(monkeypatch):
    from scripts import v2_trees
    starts=np.array(["2022-01-01","2022-12-30","2023-06-01","2024-12-31","2025-02-01"],dtype="datetime64[D]").astype(int)
    monkeypatch.setattr(v2_trees,"load",lambda key:starts if key=="date" else starts+7)
    a,b,c=v2_trees.splits()
    assert [a.tolist(),b.tolist(),c.tolist()]==[[0],[2],[4]]


def test_replay_indices_read_new_directory(tmp_path, monkeypatch):
    from package import replay
    monkeypatch.setattr(replay, "DATA", tmp_path)
    replay.indices.cache_clear()
    try:
        (tmp_path/"bist.csv").write_text("date,Close\n2026-01-05,100\n2026-01-06,105\n")
        assert replay.indices()[0]["change_percent"] == 5
    finally:
        replay.indices.cache_clear()


def test_optional_sentiment_keeps_probabilities_normalized():
    from scripts.v2_sentiment_effect import fit, apply
    tone = np.array([-.6, .8, .1, .1])
    p = np.array([[.3, .35, .35]] * 4)
    params = fit(p, np.array([0,2,1,1]), tone)
    fresh = apply(p, tone, params)
    np.testing.assert_allclose(fresh.sum(1), 1)
    assert fresh[1,2] > fresh[0,2]
