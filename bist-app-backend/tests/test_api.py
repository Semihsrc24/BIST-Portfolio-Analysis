from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from package.db import Base
from package.deps import get_db
from package.main import app
from package.routers import signals


def test_user_isolation_and_legacy_symbol():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)

    def db():
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_db] = db
    try:
        client = TestClient(app)
        headers = []
        for name in ("one", "two"):
            response = client.post("/auth/register", json={
                "email": f"{name}@example.com", "first_name": name, "last_name": "Demo",
                "password": "example-only",
            })
            assert response.status_code == 200
            headers.append({"Authorization": "Bearer " + response.json()["access_token"]})
        assert client.get("/portfolio/summary").status_code == 401
        url = "/portfolio/transactions"
        order = dict(symbol="KOZAL", side="BUY", qty=3, price=5)
        assert client.post(url, json=order, headers=headers[0]).json()["symbol"] == "TRALT"
        order["symbol"] = "ROYAL"
        assert client.post(url, json=order, headers=headers[0]).status_code == 422
        assert client.get(url, headers=headers[1]).json() == []
        position = client.get("/portfolio/summary", headers=headers[0]).json()["positions"][0]
        assert position["total_cost"] == 15.0
        assert client.post("/alarms/", json={"symbol": "ROYAL", "upper_bound": 1},
                           headers=headers[0]).status_code == 422
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_different_dates_not_ranked_together(monkeypatch):
    monkeypatch.setattr(signals, "load_model_assets", lambda: True)
    monkeypatch.setattr(signals, "BIST30_SYMBOLS", ["NEW", "OLD", "NONE"])
    rows = {"NEW": {"as_of": "2026-04-17", "buy_probability": .1},
            "OLD": {"as_of": "2026-04-16", "buy_probability": .9}}
    monkeypatch.setattr(signals, "signal", rows.get)
    result = signals.get_all_signals()
    assert result["count"] == 1
    assert result["unavailable"] == ["OLD", "NONE"]
