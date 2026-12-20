import numpy as np
import pandas as pd
import pytest

from package.intraday import N, WINDOW, timeline, clean, features, five_minute_labels


def synthetic():
    days=pd.bdate_range("2026-11-02",periods=2)
    times=timeline(days)
    prices=20+np.arange(len(times))*.01
    raw=pd.DataFrame(dict(time=times.tz_localize("Europe/Istanbul"),open=prices,
                          high=prices+.05,low=prices-.05,close=prices,volume=1200))
    return raw,days


def test_conflicts_and_duplicates_are_different():
    raw,days=synthetic()
    raw.loc[2,"volume"]=0
    raw.loc[3,"high"]=1
    raw=pd.concat([raw,raw.iloc[[0]],raw.iloc[[1]].assign(volume=1)])
    bars,counts=clean(raw,"THYAO",days)
    assert counts["duplicate"]==1 and counts["conflicting_time"]==2
    assert counts["invalid_price"]==1 and counts["nonpositive_volume"]==1
    assert len(bars)==2*N-3 and bars.index.is_unique


def test_no_overnight_target_or_window():
    raw,days=synthetic()
    bars,_=clean(raw,"AKBNK",days)
    x,_,ok=features(bars)
    idx,y,_=five_minute_labels(bars,ok)
    assert len(idx)==2*(N-WINDOW) and np.all(y==2)
    assert min(idx)==49 and max(idx)==2*N-2
    assert N-1 not in idx and N not in idx
    assert idx[len(idx)//2]==N+49
    edited=bars.copy()
    edited.iloc[:N,:4]*=9
    later,_,_=features(edited)
    pd.testing.assert_frame_equal(x.iloc[N+49:],later.iloc[N+49:])


def test_gap_breaks_input_and_target_only_in_its_session():
    raw,days=synthetic()
    bars,_=clean(raw.drop(70),"AKBNK",days)
    bars=bars.reindex(timeline(days))
    x,_,ok=features(bars)
    idx,_,_=five_minute_labels(bars,ok)
    assert 69 not in idx and 68 in idx
    assert not ok[70:N].any()
    assert ok[N+49]
    later=bars.copy()
    later.iloc[60:,:4]*=1.02
    pd.testing.assert_frame_equal(features(later)[0].iloc[:60],x.iloc[:60])


def test_unchanged_price_is_hold():
    raw,days=synthetic()
    raw.loc[50,"close"]=raw.loc[49,"close"]
    raw.loc[51,"close"]=raw.loc[49,"close"]-.01
    bars,_=clean(raw,"THYAO",days)
    _,_,ok=features(bars)
    _,y,_=five_minute_labels(bars,ok)
    assert y[:3].tolist()==[1,0,2]


def test_neural_window_does_not_see_previous_day():
    torch=pytest.importorskip("torch")
    from scripts.intraday_train import windows
    raw,days=synthetic()
    bars,_=clean(raw,"AKBNK",days)
    seq=features(bars)[1]
    idx=torch.tensor([N+49])
    first=windows(torch.from_numpy(seq),idx)
    assert torch.isfinite(first).all()
    seq[N,:2]=200
    torch.testing.assert_close(first,windows(torch.from_numpy(seq),idx))


def test_purge_uses_dates_of_final_outcomes():
    pytest.importorskip("torch")
    from scripts.intraday_train import splits
    t=np.array(["2026-10-01","2026-10-30","2026-11-03","2026-11-20","2026-11-24"],dtype="datetime64[D]").astype(int)
    assert [p.tolist() for p in splits(t,t+7)]==[[0],[2],[4]]


def test_no_tradeoff_can_pass_by_always_calling_buy():
    pytest.importorskip("torch")
    from scripts.intraday_calibrate import tune
    y = np.tile([0, 1, 2], 10)
    priors = np.full(3, 1/3)
    rejected = tune(y, np.tile([.01, .01, .98], (len(y), 1)), priors)
    assert not rejected["eligible"] and "weights" not in rejected
    accepted = tune(y, np.eye(3)[y], priors)
    assert accepted["eligible"] and accepted["validation"]["macro_f1"] == 1.0


@pytest.mark.parametrize("task", ["minute", "matched"])
def test_holdout_report_accounts_for_every_day_and_class(task):
    import json
    from package.intraday import REPORT
    path = REPORT / f"{task}.json"
    if not path.exists():
        pytest.skip("Run the intraday experiment first")
    report = json.loads(path.read_text())
    policy = report["policy"]
    assert policy["train"]["last_label"] < policy["validation"]["first"]
    assert policy["validation"]["last_label"] < policy["test"]["first"]
    pairs = [("selected", "model")]
    if task == "matched":
        pairs += [("daily", "daily"), ("hybrid", "hybrid")]
        assert report["daily_pool"] == report["observations"] + report["excluded_unmatched"]
    for key, column in pairs:
        expected = report[key]
        cm = np.sum([entry[column]["confusion_matrix"] for entry in report["by_day"]], axis=0)
        np.testing.assert_array_equal(cm, expected["confusion_matrix"])
        assert cm.sum() == report["observations"] == expected["rows"]
        assert cm.trace() == expected["correct"]
        assert cm[:, 2].sum() == expected["classes"]["AL"]["predicted"]
