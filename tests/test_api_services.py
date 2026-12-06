"""API altyapısının saf mantık testleri (FastAPI gerektirmez)."""
import os
import sys
import threading
import time
from contextlib import contextmanager

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import app_state
import pipeline_lock
import watchlist_cli
from api import jobs as jobs_mod
from api import services


# ---------- JobManager ----------
def _wait(mgr, kind, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        job = mgr.get(kind)
        if job and job["status"] in ("done", "failed"):
            return job
        time.sleep(0.01)
    raise AssertionError("iş zamanında bitmedi")


def test_job_success_and_summary():
    mgr = jobs_mod.JobManager()
    mgr.start("x", lambda a, b=1: {"sum": a + b}, 2, b=3)
    job = _wait(mgr, "x")
    assert job["status"] == "done" and job["summary"] == {"sum": 5}
    assert job["started_at"] and job["finished_at"]


def test_job_failure_is_captured():
    mgr = jobs_mod.JobManager()

    def boom():
        raise RuntimeError("patladi")

    mgr.start("x", boom)
    job = _wait(mgr, "x")
    assert job["status"] == "failed" and "patladi" in job["error"]


def test_job_rejects_parallel_same_kind_but_allows_after_finish():
    mgr = jobs_mod.JobManager()
    gate = threading.Event()
    mgr.start("x", gate.wait)
    with pytest.raises(jobs_mod.JobAlreadyRunningError):
        mgr.start("x", lambda: None)
    mgr.start("y", lambda: None)  # farklı tür serbest
    gate.set()
    _wait(mgr, "x")
    mgr.start("x", lambda: None)  # bitince yeniden başlar
    _wait(mgr, "x")


def test_job_get_unknown_returns_none():
    assert jobs_mod.JobManager().get("yok") is None


# ---------- pipeline_lock (sahte bağlantı) ----------
class _FakeCursor:
    def __init__(self, log, acquired):
        self.log, self.acquired, self._last = log, acquired, None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.log.append(sql)
        self._last = sql

    def fetchone(self):
        return (self.acquired,)


class _FakeConn:
    def __init__(self, acquired):
        self.log, self.acquired = [], acquired

    def cursor(self):
        return _FakeCursor(self.log, self.acquired)

    def commit(self):
        pass


def _patch_conn(monkeypatch, conn):
    @contextmanager
    def fake():
        yield conn

    monkeypatch.setattr(pipeline_lock, "get_db_connection", fake)


def test_lock_acquired_then_unlocked(monkeypatch):
    conn = _FakeConn(True)
    _patch_conn(monkeypatch, conn)
    with pipeline_lock.pipeline_lock():
        pass
    assert any("pg_try_advisory_lock" in s for s in conn.log)
    assert any("pg_advisory_unlock" in s for s in conn.log)


def test_lock_released_even_on_error(monkeypatch):
    conn = _FakeConn(True)
    _patch_conn(monkeypatch, conn)
    with pytest.raises(ValueError):
        with pipeline_lock.pipeline_lock():
            raise ValueError("x")
    assert any("pg_advisory_unlock" in s for s in conn.log)


def test_lock_busy_raises_and_does_not_unlock(monkeypatch):
    conn = _FakeConn(False)
    _patch_conn(monkeypatch, conn)
    with pytest.raises(pipeline_lock.PipelineBusyError):
        with pipeline_lock.pipeline_lock():
            pytest.fail("gövde çalışmamalı")
    assert not any("pg_advisory_unlock" in s for s in conn.log)


# ---------- app_state ----------
def test_sanitize_json_handles_nan_inf_nested():
    out = app_state.sanitize_json({"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": float("-inf"), "e": 2}})
    assert out == {"a": None, "b": [1.0, None], "c": {"d": None, "e": 2}}


# ---------- compute_regime ----------
def test_regime_unavailable_with_short_history():
    assert services.compute_regime([100.0] * 50)["available"] is False


def test_regime_bull_and_bear():
    bull = services.compute_regime([110.0] + [100.0] * 199)
    assert bull["available"] and bull["is_bull"] and bull["distance_pct"] > 0
    bear = services.compute_regime([90.0] + [100.0] * 199)
    assert bear["available"] and not bear["is_bull"] and bear["distance_pct"] < 0


# ---------- build_portfolio_view ----------
def test_portfolio_view_pnl_and_advice():
    positions = [{"symbol": "AAPL", "shares": 10.0, "entry_price": 100.0, "stop_loss": 90.0}]
    view = services.build_portfolio_view(
        positions,
        {"AAPL": (110.0, None)},
        realized_pnl=50.0,
        held_advice={"AAPL": {"decision": "TUT", "decision_code": "HOLD", "score": 1.0, "reasons": ["x"], "risk": {}}},
    )
    p = view["positions"][0]
    assert p["unrealized_pnl"] == 100.0 and p["unrealized_pnl_pct"] == 10.0
    assert p["advice"]["decision_code"] == "HOLD"
    cap = view["capital"]
    assert cap["invested_cost"] == 1000.0 and cap["realized_pnl"] == 50.0
    assert cap["effective_capital"] == cap["base_capital"] + 50.0
    assert cap["available_cash"] == round(cap["effective_capital"] - 1000.0, 2)


def test_portfolio_view_missing_price_and_advice():
    view = services.build_portfolio_view([{"symbol": "ZZZ", "shares": 1.0, "entry_price": 10.0, "stop_loss": None}], {}, 0.0, {})
    p = view["positions"][0]
    assert p["last_close"] is None and "advice" not in p and "unrealized_pnl" not in p


# ---------- sembol doğrulama ----------
@pytest.mark.parametrize("raw,expected", [("aapl", "AAPL"), (" brk-b ", "BRK-B"), ("BF.B", "BF.B")])
def test_validate_symbol_ok(raw, expected):
    assert watchlist_cli.validate_symbol(raw) == expected


@pytest.mark.parametrize("raw", ["", "  ", "A B", "AAPL;DROP", "-AAPL", "TOOLONGSYMBOLX", "AA$"])
def test_validate_symbol_bad(raw):
    with pytest.raises(ValueError):
        watchlist_cli.validate_symbol(raw)


# ---------- veri sağlığı ----------
from datetime import date


@pytest.mark.parametrize("latest,today,status", [
    (date(2026, 12, 3), date(2026, 12, 4), "ok"),      # Cuma sabahı: son bar Perşembe
    (date(2026, 12, 3), date(2026, 12, 7), "ok"),      # Pazartesi: beklenen son bar Cuma, 1 gün geride (tolerans)
    (date(2026, 12, 4), date(2026, 12, 7), "ok"),      # Pazartesi: Cuma verisi var
    (date(2026, 12, 2), date(2026, 12, 7), "warning"), # Çarşamba'dan beri veri yok (2 iş günü geride)
    (date(2026, 11, 27), date(2026, 12, 7), "stale"),
])
def test_data_health_statuses(latest, today, status):
    assert services.compute_data_health(latest, today)["status"] == status


def test_data_health_no_data_is_stale():
    assert services.compute_data_health(None, date(2026, 12, 4))["status"] == "stale"


def test_data_health_weekend_not_counted():
    # Cumartesi: beklenen son bar Cuma; Cuma verisi varsa sorun yok
    assert services.compute_data_health(date(2026, 12, 4), date(2026, 12, 5))["business_days_behind"] == 0


# ---------- pipeline_runner: kısmi fetch hatası görünür ----------
def test_pipeline_surfaces_partial_price_failures(monkeypatch):
    import pipeline_runner

    sent = []
    monkeypatch.setattr(pipeline_runner, "run_migrations", lambda: None)
    monkeypatch.setattr(pipeline_runner.fetch_prices, "main", lambda: {"total_records": 10, "failed": ["NVDA", "AMD"]})
    monkeypatch.setattr(pipeline_runner.fetch_news, "main", lambda: 0)
    monkeypatch.setattr(pipeline_runner.signal_engine, "run_analysis", lambda persist=True: {"warnings": [], "radar": [], "portfolio": []})
    monkeypatch.setattr(pipeline_runner, "save_state", lambda k, v: None)
    monkeypatch.setattr(pipeline_runner, "send_telegram_alert", lambda p: sent.append(p))

    result = pipeline_runner.run_full_pipeline(skip_fetch=False, notify=True, use_lock=False)
    assert any("NVDA" in w and "AMD" in w for w in result["report"]["warnings"])
    assert any("Veri uyarısı" in str(m) for m in sent)


def test_pipeline_news_failure_does_not_abort(monkeypatch):
    import pipeline_runner

    def boom():
        raise RuntimeError("haber kaynağı yok")

    monkeypatch.setattr(pipeline_runner, "run_migrations", lambda: None)
    monkeypatch.setattr(pipeline_runner.fetch_prices, "main", lambda: {"total_records": 10, "failed": []})
    monkeypatch.setattr(pipeline_runner.fetch_news, "main", boom)
    monkeypatch.setattr(pipeline_runner.signal_engine, "run_analysis", lambda persist=True: {"warnings": []})
    monkeypatch.setattr(pipeline_runner, "save_state", lambda k, v: None)
    monkeypatch.setattr(pipeline_runner, "send_telegram_alert", lambda p: None)

    result = pipeline_runner.run_full_pipeline(skip_fetch=False, notify=False, use_lock=False)
    assert any("Haber çekme" in w for w in result["report"]["warnings"])
