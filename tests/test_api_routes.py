"""Rota testleri. FastAPI + httpx kurulu değilse atlanır."""
import os
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from fastapi.testclient import TestClient

KEY = "test-key-0123456789abcdef"


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("API_KEY", KEY)
    monkeypatch.setenv("API_RUN_MIGRATIONS", "false")
    from api.app import create_app

    return TestClient(create_app())


H = {"X-API-Key": KEY}


def test_missing_key_401(client):
    assert client.get("/api/v1/status").status_code == 401


def test_wrong_key_401(client):
    assert client.get("/api/v1/status", headers={"X-API-Key": "yanlis-anahtar-0123456"}).status_code == 401


def test_unset_key_503(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setenv("API_RUN_MIGRATIONS", "false")
    from api.app import create_app

    assert TestClient(create_app()).get("/api/v1/status", headers=H).status_code == 503


def test_short_key_503(monkeypatch):
    monkeypatch.setenv("API_KEY", "kisa")
    monkeypatch.setenv("API_RUN_MIGRATIONS", "false")
    from api.app import create_app

    assert TestClient(create_app()).get("/api/v1/status", headers={"X-API-Key": "kisa"}).status_code == 503


def test_status_ok(client, monkeypatch):
    from api import services

    monkeypatch.setattr(services, "get_status", lambda p, b: {"ok": True})
    r = client.get("/api/v1/status", headers=H)
    assert r.status_code == 200 and r.json() == {"ok": True}


def test_signals_latest(client, monkeypatch):
    from api import services

    monkeypatch.setattr(services, "latest_signals", lambda *a, **k: [{"symbol": "AAPL"}])
    r = client.get("/api/v1/signals/latest?limit=5", headers=H)
    assert r.json() == {"count": 1, "signals": [{"symbol": "AAPL"}]}


def test_signals_limit_validation(client):
    assert client.get("/api/v1/signals/latest?limit=0", headers=H).status_code == 422


def test_history_bad_symbol_422(client):
    assert client.get("/api/v1/signals/AA$/history", headers=H).status_code == 422


def test_watchlist_add_bad_symbol_422(client):
    assert client.post("/api/v1/watchlist", json={"symbol": "A B"}, headers=H).status_code == 422


def test_watchlist_remove_missing_404(client, monkeypatch):
    import watchlist_cli

    def raiser(s):
        raise LookupError("yok")

    monkeypatch.setattr(watchlist_cli, "remove_symbol", raiser)
    assert client.delete("/api/v1/watchlist/NFLX", headers=H).status_code == 404


def test_buy_validates_body(client):
    r = client.post("/api/v1/portfolio/positions?symbol=AAPL", json={"shares": -1, "entry_price": 10}, headers=H)
    assert r.status_code == 422


def test_sell_missing_position_404(client, monkeypatch):
    import portfolio_cli

    def raiser(*a, **k):
        raise portfolio_cli.PositionNotFoundError("yok")

    monkeypatch.setattr(portfolio_cli, "sell_position", raiser)
    assert client.post("/api/v1/portfolio/positions/AAPL/sell", json={}, headers=H).status_code == 404


def test_backtest_summary_404_when_absent(client, monkeypatch):
    import api.routes as routes

    monkeypatch.setattr(routes, "load_state", lambda k: None)
    assert client.get("/api/v1/backtest/summary", headers=H).status_code == 404


def test_pipeline_run_202_then_409(client, monkeypatch):
    import threading

    import api.routes as routes
    from api.jobs import JobManager

    gate = threading.Event()
    mgr = JobManager()
    monkeypatch.setattr(routes, "jobs", mgr)
    monkeypatch.setattr(routes, "_pipeline_job", lambda skip, notify: gate.wait() or {})
    assert client.post("/api/v1/pipeline/run", headers=H).status_code == 202
    assert client.post("/api/v1/pipeline/run", headers=H).status_code == 409
    gate.set()


def test_rag_validation(client):
    assert client.post("/api/v1/rag/query", json={"question": "a"}, headers=H).status_code == 422


def test_dashboard_served_and_root_redirects(client):
    r = client.get("/dashboard/")
    assert r.status_code == 200 and "Alpha Engine" in r.text
    r2 = client.get("/", follow_redirects=False)
    assert r2.status_code in (302, 307) and r2.headers["location"] == "/dashboard/"
