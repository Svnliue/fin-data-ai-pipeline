"""Alpaca Paper Trading broker katmani, senkronizasyon, oto-emir ve API testleri (tamamen cevrimdisi mock)."""
import os
import sys
from contextlib import contextmanager
from datetime import date

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import broker


class _FakeResp:
    def __init__(self, status_code=200, data=None):
        self.status_code = status_code
        self._data = data
        self.text = "" if data is None else str(data)

    def json(self):
        return self._data


# ---------- Guvenlik korumasi: canli URL engeli ----------
def test_live_alpaca_url_is_blocked_by_default():
    with pytest.raises(broker.BrokerConfigError):
        broker.AlpacaPaperBroker(
            api_key="PKTEST",
            secret_key="SKTEST",
            base_url="https://api.alpaca.markets",
            allow_live=False,
        )


def test_paper_url_is_accepted_and_marked_paper():
    brk = broker.AlpacaPaperBroker(api_key="PKTEST", secret_key="SKTEST")
    assert brk.paper is True
    assert "paper-api.alpaca.markets" in brk.base_url


# ---------- Emir tipleri: OTO GTC stop ve $100 notional ----------
def test_whole_share_buy_attaches_oto_stop_loss(monkeypatch):
    captured = []

    def fake_request(method, url, headers=None, params=None, json=None, timeout=15):
        captured.append((method, url, json))
        return _FakeResp(200, {"id": "ord-1", "symbol": "NVDA", "side": "buy", "type": "market", "qty": "5", "status": "accepted"})

    monkeypatch.setattr(broker.requests, "request", fake_request)
    brk = broker.AlpacaPaperBroker(api_key="PK", secret_key="SK")
    order = brk.submit_buy("NVDA", qty=5, stop_loss=131.25, client_order_id="alpha-buy-NVDA-2026-12-14")

    assert order["id"] == "ord-1"
    method, url, payload = captured[0]
    assert method == "POST" and url.endswith("/v2/orders")
    assert payload["qty"] == "5"
    assert payload["order_class"] == "oto"
    assert payload["stop_loss"] == {"stop_price": "131.25"}
    assert payload["client_order_id"] == "alpha-buy-NVDA-2026-12-14"


def test_notional_dollar_buy_omits_oto_for_fractional_support(monkeypatch):
    captured = []

    def fake_request(method, url, headers=None, params=None, json=None, timeout=15):
        captured.append(json)
        return _FakeResp(200, {"id": "ord-2", "symbol": "NVDA", "side": "buy", "type": "market", "notional": "100.00", "status": "accepted"})

    monkeypatch.setattr(broker.requests, "request", fake_request)
    brk = broker.AlpacaPaperBroker(api_key="PK", secret_key="SK")
    order = brk.submit_buy("NVDA", notional=100.0, stop_loss=130.0)

    assert order["notional"] == 100.0
    assert captured[0]["notional"] == "100.00"
    assert "order_class" not in captured[0]
    assert "stop_loss" not in captured[0]


# ---------- Satis oncesi acik stop iptali & Trailing stop asla dusmez ----------
def test_sell_cancels_open_stop_before_closing_position(monkeypatch):
    calls = []

    def fake_request(method, url, headers=None, params=None, json=None, timeout=15):
        calls.append((method, url))
        if method == "GET" and "/v2/orders" in url:
            return _FakeResp(200, [{"id": "stop-99", "symbol": "NVDA", "side": "sell", "type": "stop", "stop_price": "135.00"}])
        if method == "DELETE" and "/v2/orders/stop-99" in url:
            return _FakeResp(204, None)
        if method == "DELETE" and "/v2/positions/NVDA" in url:
            return _FakeResp(200, {"id": "close-1", "symbol": "NVDA", "side": "sell", "status": "accepted"})
        raise AssertionError(f"Beklenmeyen istek: {method} {url}")

    monkeypatch.setattr(broker.requests, "request", fake_request)
    brk = broker.AlpacaPaperBroker(api_key="PK", secret_key="SK")
    res = brk.submit_sell("NVDA", close_all=True)

    assert res["id"] == "close-1"
    assert ("DELETE", f"{brk.base_url}/v2/orders/stop-99") in calls
    assert ("DELETE", f"{brk.base_url}/v2/positions/NVDA") in calls


def test_replace_stop_never_lowers_existing_gtc_stop(monkeypatch):
    calls = []

    def fake_request(method, url, headers=None, params=None, json=None, timeout=15):
        calls.append((method, url, json))
        if method == "GET":
            return _FakeResp(200, [{"id": "stop-1", "symbol": "AAPL", "side": "sell", "type": "stop", "stop_price": "195.00"}])
        if method == "DELETE":
            return _FakeResp(204, None)
        return _FakeResp(200, {"id": "stop-2", "symbol": "AAPL", "side": "sell", "type": "stop", "stop_price": "202.00", "status": "accepted"})

    monkeypatch.setattr(broker.requests, "request", fake_request)
    brk = broker.AlpacaPaperBroker(api_key="PK", secret_key="SK")

    # Daha dusuk stop istenirse degistirmemeli
    res_low = brk.replace_or_set_stop("AAPL", qty=5, stop_price=190.0)
    assert res_low["action"] == "unchanged"
    assert not any(m == "POST" for m, _, _ in calls)

    # Daha yuksek stop istenirse eskisini iptal edip yenisini GTC kurmali
    res_hi = brk.replace_or_set_stop("AAPL", qty=5, stop_price=202.0)
    assert res_hi["action"] == "stop_updated"
    post_payload = next(p for m, _, p in calls if m == "POST")
    assert post_payload["time_in_force"] == "gtc" and post_payload["stop_price"] == "202.00"


# ---------- Gun ici stop-out senkronizasyonu (Alpaca -> local trades/portfolio) ----------
def test_sync_broker_records_intraday_stop_exit_and_adds_new_position(monkeypatch):
    executed = []

    class Cur:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params=None):
            executed.append((sql.strip(), params))
        def fetchall(self):
            # Yerelde NVDA acik gorunuyor (Alpaca'da stop ile kapanmis olacak)
            return [("NVDA", 10.0, 100.0, 95.0, date(2026, 12, 1))]

    class Conn:
        def cursor(self): return Cur()
        def commit(self): pass

    @contextmanager
    def fake_db():
        yield Conn()

    class FakeBroker:
        def list_positions(self):
            # NVDA artik yok (kapandi); MSFT yeni acilmis
            return [{"symbol": "MSFT", "qty": 4.0, "avg_entry_price": 420.0, "current_price": 425.0, "market_value": 1700.0, "unrealized_pl": 20.0, "unrealized_plpc": 1.19}]

        def list_closed_orders(self, symbol=None, limit=10):
            return [{"symbol": "NVDA", "side": "sell", "type": "stop", "status": "filled", "filled_avg_price": 94.80}]

    monkeypatch.setattr(broker, "get_db_connection", fake_db)
    monkeypatch.setattr(broker, "get_all_asset_map", lambda: {"NVDA": "STOCK", "MSFT": "STOCK"})
    monkeypatch.setattr(broker, "_get_latest_atr", lambda sym, px: 5.0)

    res = broker.sync_broker_to_db(FakeBroker())
    assert res["synced_open"] == 1
    assert res["added_local"] == ["MSFT"]
    assert len(res["closed_detected"]) == 1
    assert res["closed_detected"][0]["exit_price"] == 94.80
    assert res["closed_detected"][0]["realized_pnl"] == -52.0
    assert any("INSERT INTO trades" in sql for sql, _ in executed)
    assert any("DELETE FROM portfolio_positions" in sql for sql, _ in executed)
    assert any("INSERT INTO portfolio_positions" in sql for sql, _ in executed)


# ---------- Oto-emir yurutme & cift emir korumasi ----------
def test_execute_report_orders_handles_exit_hold_buy_and_idempotency(monkeypatch):
    submitted_actions = []

    class FakeBroker:
        def submit_sell(self, sym, qty=None, close_all=False, client_order_id=None):
            submitted_actions.append(("sell", sym, close_all, client_order_id))
            return {"id": "s1", "status": "accepted", "raw": {}}

        def replace_or_set_stop(self, sym, qty, stop_price, client_order_id=None):
            submitted_actions.append(("stop", sym, stop_price))
            return {"id": "st1", "status": "accepted", "action": "stop_updated", "raw": {}}

        def submit_buy(self, sym, qty=None, notional=None, stop_loss=None, client_order_id=None):
            submitted_actions.append(("buy", sym, qty, notional, stop_loss, client_order_id))
            return {"id": "b1", "status": "accepted", "raw": {}}

    seen_cids = set()
    monkeypatch.setattr(broker, "_already_submitted", lambda cid: cid in seen_cids)
    monkeypatch.setattr(broker, "record_broker_order", lambda *a, **kw: seen_cids.add(kw.get("client_order_id")))

    report = {
        "portfolio": [
            {"symbol": "AMD", "decision": "POZİSYONU KAPAT", "decision_code": "EXIT", "risk": {"bar_date": "2026-12-14", "shares": 5}},
            {"symbol": "AAPL", "decision": "TUT", "decision_code": "HOLD", "risk": {"bar_date": "2026-12-14", "shares": 3, "stop_loss": 210.0}},
        ],
        "radar": [
            {"symbol": "NVDA", "decision": "GÜÇLÜ AL", "decision_code": "STRONG_BUY", "risk": {"bar_date": "2026-12-14", "shares": 4.7, "position_usd": 658.0, "stop_loss": 130.0}},
        ],
    }

    r1 = broker.execute_report_orders(report, FakeBroker())
    assert len(r1["executed"]) == 3
    # NVDA icin 4.7 hisse -> 4 tam hisse + OTO stop_loss baglanmali
    buy_call = next(x for x in submitted_actions if x[0] == "buy")
    assert buy_call[1] == "NVDA" and buy_call[2] == 4.0 and buy_call[4] == 130.0

    # Ayni rapor ikinci kez calisirsa EXIT ve BUY tekrar gonderilmemeli
    r2 = broker.execute_report_orders(report, FakeBroker())
    assert any(s["symbol"] == "NVDA" and s["reason"] == "already_submitted" for s in r2["skipped"])
    assert any(s["symbol"] == "AMD" and s["reason"] == "already_submitted" for s in r2["skipped"])


# ---------- API uclari ----------
def test_broker_api_routes(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from api.app import create_app

    key = "test-key-0123456789abcdef"
    monkeypatch.setenv("API_KEY", key)
    monkeypatch.setenv("API_RUN_MIGRATIONS", "false")
    monkeypatch.setenv("BROKER_MODE", "none")

    client = TestClient(create_app())
    headers = {"X-API-Key": key}

    # Yapilandirilmamisken 200 + configured=False
    r = client.get("/api/v1/broker/status", headers=headers)
    assert r.status_code == 200 and r.json()["configured"] is False

    # Yapilandirilmamisken sync/order 400 doner
    assert client.post("/api/v1/broker/sync", headers=headers).status_code == 400
    assert client.post("/api/v1/broker/order", json={"symbol": "NVDA", "side": "buy", "notional": 100}, headers=headers).status_code == 400

    # Gecersiz side 422 doner
    assert client.post("/api/v1/broker/order", json={"symbol": "NVDA", "side": "hold", "notional": 100}, headers=headers).status_code == 422
