"""Tests for V4 (primary 2-week) and V3 (experimental 60-min) FastAPI ranking endpoints."""
import json

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from package.main import app
from package.routers import signals
from package.services import analysis_service, ranking_service
from package.v3 import DATA as V3_DATA, MODEL as V3_MODEL
from package.v4 import MODEL as V4_MODEL, SOURCE as V4_SOURCE


def test_sha256_tamper_rejected(tmp_path):
    (tmp_path / "model.txt").write_text("tampered", encoding="utf-8")
    (tmp_path / "policy.json").write_text(json.dumps({"sha256": {"model.txt": "0" * 64}}), encoding="utf-8")
    with pytest.raises(ranking_service.RankingUnavailable):
        ranking_service._load_booster(tmp_path)


def test_ranking_unavailable_returns_503(monkeypatch):
    def boom(*args, **kwargs):
        raise ranking_service.RankingUnavailable("missing")

    monkeypatch.setattr("package.routers.rankings.get_v4_rankings", boom)
    client = TestClient(app)
    resp = client.get("/rankings/v4")
    assert resp.status_code == 503


def assert_research_only(data):
    assert data["trade_enabled"] is False
    assert data["model_mode"] == "ranking"
    assert not any(k.endswith("_probability") for k in data)
    assert "recommendation" not in data and "confidence" not in data


def test_rank_only_contract_even_with_legacy_trade_flag(monkeypatch):
    # Runs in CI without model binaries or price history. Liquid and overall ranks differ.
    policy = dict(trade=True, top=10, keep=20, horizon=10, model="h10_huber_liq",
                  sha256={"model.txt": "old"})
    frame = pd.DataFrame([
        dict(symbol=symbol, all_rank=i, price=100., score_bps=score, liquid_rank=liq,
             in_liquid_100=liq is not None, tier="TOP_10" if liq else "NON_LIQUID",
             ret_1d_pct=None, ret_5d_pct=None, ret_60d_pct=None, vol_60d_pct=None)
        for i, (symbol, score, liq) in enumerate([
            ("ASELS", 90, None), ("THYAO", 75, 1), ("GARAN", -12, 2)
        ], 1)
    ])
    snapshot = dict(as_of="2026-12-15", source="archive", frame=frame, policy=policy)
    monkeypatch.setenv("BIST_MODEL_VARIANT", "v4")
    monkeypatch.setattr(ranking_service, "_v4_archive_snapshot", lambda: snapshot)
    monkeypatch.setattr(ranking_service, "lookup", lambda *a, **kw: (None, None))
    monkeypatch.setattr(ranking_service, "load_v4_assets", lambda: (None, policy))
    monkeypatch.setattr(ranking_service, "load_v3_assets", lambda: (None, dict(policy, trade=False)))
    monkeypatch.setattr(analysis_service, "load_model_assets", lambda: (None, policy))
    monkeypatch.setattr(signals, "load_model_assets", lambda: (None, policy))
    monkeypatch.setattr(signals, "BIST30_SYMBOLS", ["GARAN", "THYAO", "ASELS"])
    monkeypatch.setattr(ranking_service, "BIST30_SYMBOLS", ["GARAN", "THYAO"])
    client = TestClient(app)
    assert client.get("/rankings/status").json()["models"]["v4"]["trade_enabled"] is False
    for universe, expected in (("all", [100, 50, 0]), ("liquid", [100, 0]), ("bist30", [100, 0])):
        data = client.get(f"/rankings/v4?universe={universe}").json()
        assert data["trade_enabled"] is False
        assert [r["percentile"] for r in data["items"]] == expected
    stock = client.get("/rankings/v4/THYAO").json()
    assert stock["trade_enabled"] is False and stock["item"]["rank"] == 1
    analysis = client.get("/analyze/THYAO").json()
    assert_research_only(analysis)
    assert analysis["all_rank"] == 2 and analysis["liquid_rank"] == 1
    assert analysis["score_bps"] == stock["item"]["score_bps"] == 75
    rows = client.get("/signals/all").json()["signals"]
    assert [r["symbol"] for r in rows] == ["ASELS", "THYAO", "GARAN"]
    assert rows[0]["liquid_rank"] is None
    for row in rows:
        assert_research_only(row)


def test_v4_and_v3_live_endpoints_when_local_artifacts_present(monkeypatch):
    if not (V4_MODEL / "policy.json").is_file() or not V4_SOURCE.is_file():
        pytest.skip("Requires local V4 bundle and daily archive")
    monkeypatch.setenv("BIST_OFFLINE", "1")
    monkeypatch.delenv("BIST_MODEL_VARIANT", raising=False)
    analysis_service.load_model_assets.cache_clear()
    ranking_service.clear_caches()
    try:
        client = TestClient(app)

        st = client.get("/rankings/status")
        assert st.status_code == 200
        body = st.json()
        assert body["active_variant"] == "v4"
        assert body["models"]["v4"]["available"] is True
        assert body["models"]["v4"]["trade_enabled"] is False

        r4 = client.get("/rankings/v4?top=10&universe=liquid")
        assert r4.status_code == 200
        d4 = r4.json()
        assert d4["trade_enabled"] is False
        assert d4["variant"] == "v4" and d4["policy_top"] == 10 and d4["policy_keep"] == 20
        assert len(d4["items"]) == 10
        scores = [it["score_bps"] for it in d4["items"]]
        assert scores == sorted(scores, reverse=True)
        assert all(it["tier"] == "TOP_10" for it in d4["items"])

        sym = client.get("/rankings/v4/THYAO")
        assert sym.status_code == 200
        assert sym.json()["item"]["symbol"] == "THYAO"

        legacy = client.get("/rankings/v4/KOZAL")
        assert legacy.status_code == 200
        assert legacy.json()["item"]["symbol"] == "TRALT"

        an = client.get("/analyze/THYAO")
        assert an.status_code == 200
        ad = an.json()
        assert ad["model_variant"] == "v4" and ad["horizon_days"] == 10
        assert_research_only(ad)
        assert ad["score_bps"] == sym.json()["item"]["score_bps"]
        assert ad["all_rank"] == sym.json()["all_rank"]
        assert ad["liquid_rank"] == sym.json()["liquid_rank"]

        sig = client.get("/signals/all")
        assert sig.status_code == 200
        sd = sig.json()
        assert sd["count"] >= 25
        assert all(row["model_variant"] == "v4" for row in sd["signals"])
        assert sd["signals"] == sorted(sd["signals"], key=lambda r: r["all_rank"])
        for row in sd["signals"]:
            assert_research_only(row)

        if (V3_MODEL / "policy.json").is_file() and (V3_DATA / "x.npy").is_file():
            r3 = client.get("/rankings/v3?top=5&universe=liquid")
            assert r3.status_code == 200
            d3 = r3.json()
            assert d3["variant"] == "v3" and d3["trade_enabled"] is False
            assert len(d3["items"]) == 5
            s3 = [it["score_bps"] for it in d3["items"]]
            assert s3 == sorted(s3, reverse=True)
            assert all(it["cost_bps"] > 0 for it in d3["items"])
    finally:
        analysis_service.load_model_assets.cache_clear()
        ranking_service.clear_caches()
