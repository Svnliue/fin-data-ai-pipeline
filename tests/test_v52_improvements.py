"""v5.2 oncelik sirali hata duzeltmeleri ve strateji/panel iyilestirmelerinin testleri."""
import os
import sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import polars as pl
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import signal_engine
from api import services
from fetch_news import _normalize_title
from fetch_prices import _filter_incomplete_intraday_bar, _sanitize_price_bars
from market_calendar import is_nyse_early_close, is_nyse_holiday
from notifier import format_report_message, split_telegram_message


def _base_bull_row(**overrides) -> dict:
    row = {
        "price_date": date(2026, 12, 10),
        "open": 104.0,
        "high": 106.0,
        "low": 103.0,
        "close": 105.0,
        "sma_20": 101.0,
        "sma_50": 97.0,
        "sma_200": 90.0,
        "rsi_14": 58.0,
        "atr_14": 2.5,
        "adx_14": 28.0,
        "plus_di_14": 30.0,
        "minus_di_14": 14.0,
        "vol_ratio": 1.3,
        "rs_vs_qqq_pct": 4.0,
        "price_diff": 1.0,
    }
    row.update(overrides)
    return row


# ---------- P1: Parcali hisse & dogru kilit nedeni ----------
def test_fractional_shares_allow_expensive_stock_entry(monkeypatch):
    monkeypatch.setattr(signal_engine, "ALLOW_FRACTIONAL_SHARES", True)
    row = _base_bull_row(close=900.0, sma_20=870.0, sma_50=840.0, sma_200=780.0, atr_14=40.0)
    # 3*ATR = 120 risk/share; %1 risk = $100 -> 0.8333 hisse (~$750)
    dec, _, _, risk = signal_engine.generate_signal(row, "STOCK", 0.0, True, available_cash=10000.0, effective_capital=10000.0)
    assert dec in ("AL", "GÜÇLÜ AL")
    assert 0.8 < risk["shares"] < 0.9
    assert risk["position_usd"] > 700.0


def test_integer_mode_reports_risk_limit_not_false_cash_shortage(monkeypatch):
    monkeypatch.setattr(signal_engine, "ALLOW_FRACTIONAL_SHARES", False)
    row = _base_bull_row(close=900.0, sma_20=870.0, sma_50=840.0, sma_200=780.0, atr_14=40.0)
    dec, _, _, risk = signal_engine.generate_signal(row, "STOCK", 0.0, True, available_cash=10000.0, effective_capital=10000.0)
    assert risk["shares"] == 0
    assert "Risk Limiti Yetersiz" in dec
    assert "Yetersiz Serbest Nakit" not in dec


# ---------- P1: TP-1 breakeven stop DB'ye erken yazilmaz ----------
def test_tp1_does_not_prematurely_overwrite_active_trailing_stop():
    row = _base_bull_row(close=110.0, sma_20=106.0, sma_50=102.0, atr_14=3.0)
    pos = {"shares": 10.0, "entry_price": 100.0, "stop_loss": 92.0, "tp1": 108.0, "tp2": 120.0, "scaled_out": False}
    dec, _, _, risk = signal_engine.evaluate_held_position(row, pos, "STOCK", 0.2)
    assert dec.startswith("KISMİ KÂR AL")
    # Aktif trailing stop: max(92.0, 110 - 9 = 101.0) = 101.0 (veya eger 98 olsaydi maliyete cekilmezdi)
    assert risk["breakeven_stop"] is not None
    assert risk["breakeven_stop"] >= 100.2

    # Daha dar ATR'siz senaryo: close=107, prev_sl=92, tp1=106 -> candidate_sl = 107 - 9 = 98 < breakeven 100.2
    row2 = _base_bull_row(close=107.0, sma_20=104.0, sma_50=101.0, atr_14=3.0)
    pos2 = {"shares": 10.0, "entry_price": 100.0, "stop_loss": 92.0, "tp1": 106.0, "tp2": 120.0, "scaled_out": False}
    dec2, _, _, risk2 = signal_engine.evaluate_held_position(row2, pos2, "STOCK", 0.2)
    assert dec2.startswith("KISMİ KÂR AL")
    assert risk2["stop_loss"] == 98.0  # henuz satilmadi, DB'ye maliyete cekilmis stop yazilmaz
    assert risk2["breakeven_stop"] == 100.2  # satis sonrasi onerilen stop ayri donulur


# ---------- P1: Rapordaki gercek serbest nakit bozulmaz ----------
def test_run_analysis_preserves_actual_available_cash(monkeypatch):
    monkeypatch.setattr(signal_engine, "get_active_asset_map", lambda: {"AAPL": "STOCK", "MSFT": "STOCK"})
    monkeypatch.setattr(signal_engine, "get_all_asset_map", lambda: {"AAPL": "STOCK", "MSFT": "STOCK"})
    monkeypatch.setattr(signal_engine, "load_portfolio_positions", lambda: {})
    monkeypatch.setattr(signal_engine, "load_realized_pnl", lambda: 0.0)
    monkeypatch.setattr(signal_engine, "load_daily_realized_pnl", lambda: 0.0)
    monkeypatch.setattr(signal_engine, "load_prices_df", lambda: pl.DataFrame({"symbol": ["QQQ"], "price_date": [date(2026, 12, 10)], "close": [500.0]}))
    monkeypatch.setattr(signal_engine, "get_benchmark_metrics", lambda df: (True, 500.0, 480.0, 0.03))
    seen_sent_syms = []
    monkeypatch.setattr(signal_engine, "compute_finbert_sentiment", lambda syms: seen_sent_syms.extend(syms) or {s: (0.25 if s == "QQQ" else 0.0, 0.0, 0) for s in syms})
    monkeypatch.setattr(signal_engine, "get_days_to_earnings", lambda sym, atype: None)

    tech_rows = pl.DataFrame([
        {**_base_bull_row(), "symbol": "AAPL"},
        {**_base_bull_row(close=120.0, sma_20=116.0, sma_50=112.0, sma_200=100.0), "symbol": "MSFT"},
    ])
    monkeypatch.setattr(signal_engine, "compute_technical_and_risk", lambda df, syms, qqq_ret: tech_rows)

    rep = signal_engine.run_analysis(persist=False, check_stale=False)
    assert "QQQ" in seen_sent_syms
    assert rep["macro"]["sentiment"] == 0.25
    assert rep["capital"]["available_cash"] == signal_engine.PORTFOLIO_CAPITAL
    assert rep["capital"]["projected_cash_after_signals"] < signal_engine.PORTFOLIO_CAPITAL


# ---------- P1 & P2: Makro rejim fail-safe ve histerezis ----------
def test_benchmark_metrics_fails_safe_on_insufficient_history():
    df = pl.DataFrame({"symbol": ["QQQ"] * 50, "price_date": [date(2026, 1, 1) + timedelta(days=i) for i in range(50)], "close": [500.0] * 50})
    is_bull, close, sma, _ = signal_engine.get_benchmark_metrics(df)
    assert is_bull is False and close == 0.0 and sma == 0.0


def test_benchmark_metrics_applies_hysteresis_band():
    # Ilk 205 gun 100.0 (boga), sonra 99.5 (%0.5 altinda -> %1 histerezis bandi icinde hala boga kalmali)
    closes = [100.0] * 205 + [99.5]
    df = pl.DataFrame({
        "symbol": ["QQQ"] * len(closes),
        "price_date": [date(2025, 1, 1) + timedelta(days=i) for i in range(len(closes))],
        "close": closes,
    })
    is_bull, _, _, _ = signal_engine.get_benchmark_metrics(df)
    assert is_bull is True

    # 98.5 (%1.5 altinda -> ayi rejimine gecmeli)
    closes_bear = [100.0] * 205 + [98.5]
    df_bear = pl.DataFrame({
        "symbol": ["QQQ"] * len(closes_bear),
        "price_date": [date(2025, 1, 1) + timedelta(days=i) for i in range(len(closes_bear))],
        "close": closes_bear,
    })
    is_bull2, _, _, _ = signal_engine.get_benchmark_metrics(df_bear)
    assert is_bull2 is False


# ---------- P2: +DI/-DI, asiri uzama, haber-tek-basina-al kilidi ----------
def test_minus_di_greater_than_plus_di_locks_buy():
    row = _base_bull_row(plus_di_14=15.0, minus_di_14=28.0)
    dec, _, _, _ = signal_engine.generate_signal(row, "STOCK", 0.5, True)
    assert "Düşüş Yönlü Trend" in dec


def test_overextended_price_locks_buy():
    # (120 - 100) / 3.0 = 6.67x ATR > 3.0x
    row = _base_bull_row(close=120.0, sma_20=100.0, sma_50=95.0, atr_14=3.0)
    dec, _, _, risk = signal_engine.generate_signal(row, "STOCK", 0.5, True)
    assert "Aşırı Uzamış Fiyat" in dec
    assert risk["extension_atr"] > 3.0


def test_news_alone_without_technical_trend_cannot_trigger_buy():
    # Yatay MA (0), RS +0.5, hacim +0.5 -> tech=1.0 vs RS +0.5, hacim 0 -> tech=0.5 + FinBERT 0.75 = 1.25 < 1.5
    # Ayrica RSI<35 (+1.0) degil ama buy esigini sadece haberle asan yapay senaryo:
    row = _base_bull_row(close=100.0, sma_20=102.0, sma_50=100.0, rs_vs_qqq_pct=4.0, vol_ratio=1.0)
    dec, score, _, risk = signal_engine.generate_signal(row, "STOCK", 0.8, True)
    assert risk["tech_score"] == 0.5
    assert not dec.startswith(("AL", "GÜÇLÜ AL"))


# ---------- P2: Pozisyon cikisinda testere azaltma + gun ici stop + makro ayi uyarisi ----------
def test_held_position_avoids_whipsaw_on_shallow_sma20_dip():
    # Fiyat SMA20'nin hafif altinda ama SMA50 ustunde, RS zayif (-0.5) -> panik cikis yapmamali, izleniyor demeli
    row = _base_bull_row(close=99.5, sma_20=100.0, sma_50=95.0, sma_200=85.0, rs_vs_qqq_pct=-3.0, vol_ratio=1.0, low=99.0)
    pos = {"shares": 10.0, "entry_price": 96.0, "stop_loss": 90.0, "tp1": 105.0, "tp2": 115.0, "scaled_out": False}
    dec, score, _, _ = signal_engine.evaluate_held_position(row, pos, "STOCK", 0.0, is_macro_bull=True)
    assert score == -0.5
    assert dec.startswith("TUT")
    assert "SMA20 Altında" in dec


def test_held_position_flags_intraday_stop_breach_and_macro_bear():
    row = _base_bull_row(close=102.0, low=94.5, sma_20=100.0, sma_50=96.0, atr_14=3.0)
    pos = {"shares": 10.0, "entry_price": 98.0, "stop_loss": 95.0, "tp1": 110.0, "tp2": 120.0, "scaled_out": False}
    dec, _, _, risk = signal_engine.evaluate_held_position(row, pos, "STOCK", 0.0, is_macro_bull=False)
    assert risk["intraday_stop_breached"] is True
    assert risk["macro_bear_warning"] is True
    assert risk["stop_loss"] == 96.0  # makro ayida 2.0x ATR = 102 - 6 = 96.0 (normalde 102 - 9 = 93 -> 95)
    assert "Makro Ayı" in dec and "Stopu Test Etti" in dec


def test_circuit_breaker_reacts_to_daily_mtm_drop_and_effective_capital():
    # Efektif sermaye $20,000 -> -$350 (%1.75) artik devre kesici tetiklememeli
    tripped, _ = signal_engine.evaluate_circuit_breaker(effective_capital=20000.0, daily_pnl=-350.0, base_capital=10000.0, peak_capital=20000.0)
    assert tripped is False
    # Gun ici gerceklesmemis -$700 (%3.5) -> tetiklemeli
    tripped2, reason = signal_engine.evaluate_circuit_breaker(effective_capital=20000.0, daily_pnl=0.0, base_capital=10000.0, peak_capital=20000.0, daily_mtm_change=-700.0)
    assert tripped2 is True and "Gunluk Zarar" in reason


# ---------- P3: Sinyal hafizasi, bolunme uyarisi, TP1/SL temas sirasi ----------
def test_summarize_signal_context_detects_new_vs_continuing_and_trend():
    prev = [
        {"signal_date": "2026-12-09", "decision_code": "NEUTRAL", "score": 0.5},
        {"signal_date": "2026-12-08", "decision_code": "NEUTRAL", "score": 0.0},
    ]
    ctx_new = signal_engine.summarize_signal_context(prev, "BUY", 2.0, current_bar_date="2026-12-10")
    assert ctx_new["is_new_action"] is True
    assert ctx_new["status_label"] == "YENİ AL"
    assert ctx_new["score_trend"] == "YÜKSELİYOR"

    prev_cont = [
        {"signal_date": "2026-12-09", "decision_code": "BUY", "score": 2.0},
        {"signal_date": "2026-12-08", "decision_code": "STRONG_BUY", "score": 2.5},
    ]
    ctx_cont = signal_engine.summarize_signal_context(prev_cont, "BUY", 1.5, current_bar_date="2026-12-10")
    assert ctx_cont["is_new_action"] is False
    assert ctx_cont["streak_days"] == 3
    assert "3. gün" in ctx_cont["status_label"]
    assert ctx_cont["score_trend"] == "ZAYIFLIYOR"


def test_detect_split_anomalies_warns_on_price_scale_mismatch():
    df = pl.DataFrame({
        "symbol": ["NVDA", "NVDA"],
        "price_date": [date(2026, 12, 9), date(2026, 12, 10)],
        "close": [120.0, 122.0],
    })
    warnings = signal_engine.detect_split_anomalies(df, {"NVDA": {"entry_price": 1200.0, "shares": 1.0}})
    assert len(warnings) == 1 and "Bölünme" in warnings[0]


def test_evaluate_hit_order_tp1_vs_sl():
    assert signal_engine.evaluate_hit_order([(104, 99), (112, 102)], stop_loss=95.0, tp1=110.0) == "TP1"
    assert signal_engine.evaluate_hit_order([(102, 94), (115, 100)], stop_loss=95.0, tp1=110.0) == "SL"
    assert signal_engine.evaluate_hit_order([(112, 94)], stop_loss=95.0, tp1=110.0) == "BOTH"
    assert signal_engine.evaluate_hit_order([(105, 98), (106, 97)], stop_loss=95.0, tp1=110.0) == "NONE"


# ---------- P3 & P4: Veri temizleme, kopya baslik, takvim, Telegram ----------
def test_price_sanitizer_drops_corrupt_and_zero_volume_today():
    ny = ZoneInfo("America/New_York")
    now = datetime(2026, 12, 10, 16, 20, tzinfo=ny)
    df = pl.DataFrame({
        "symbol": ["AAPL"] * 4,
        "price_date": [date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9), date(2026, 12, 10)],
        "open_price": [100.0, -5.0, 102.0, 103.0],
        "high_price": [105.0, 105.0, 100.0, 105.0],
        "low_price": [99.0, 99.0, 104.0, 102.0],  # 3. satirda high < low bozuk
        "close_price": [104.0, 104.0, 101.0, 104.0],
        "volume": [1000, 1000, 1000, 0],  # bugunku 0 hacimli yarim bar
    })
    cleaned = _sanitize_price_bars(df, symbol="AAPL", now_ny=now)
    assert cleaned.height == 1
    assert cleaned["price_date"][0] == date(2026, 12, 7)


def test_nyse_early_close_and_holiday_aware_data_health():
    # 2026 Thanksgiving = 26 Kasim Persembe -> Black Friday = 27 Kasim Cuma (erken kapanis)
    assert is_nyse_early_close(date(2026, 11, 27)) is True
    assert is_nyse_holiday(date(2026, 12, 25)) is True

    # 28 Aralik Pazartesi: 25 Aralik Noel tatili oldugu icin beklenen son bar 24 Aralik!
    health = services.compute_data_health(date(2026, 12, 24), date(2026, 12, 28))
    assert health["status"] == "ok" and health["business_days_behind"] == 0

    # Black Friday 12:30 ET -> bugunku yarim bar elenmeli; 13:20 ET -> kalmali
    ny = ZoneInfo("America/New_York")
    df = pl.DataFrame({"symbol": ["AAPL", "AAPL"], "price_date": [date(2026, 11, 25), date(2026, 11, 27)], "close_price": [100.0, 101.0]})
    assert _filter_incomplete_intraday_bar(df, now_ny=datetime(2026, 11, 27, 12, 30, tzinfo=ny)).height == 1
    assert _filter_incomplete_intraday_bar(df, now_ny=datetime(2026, 11, 27, 13, 20, tzinfo=ny)).height == 2


def test_duplicate_syndicated_news_titles_do_not_trigger_false_shock(monkeypatch):
    now = datetime.now(timezone.utc)
    # Ayni uzun baslik 3 farkli kaynaktan gelmis -> shock tetiklememeli
    title = "Company Faces Minor Regulatory Inquiry Over Supply Chain Reporting"
    rows = [
        (i, "AAPL", title, "summary", -0.90, now - timedelta(hours=i))
        for i in range(1, 5)
    ]
    from test_engine import _fake_news_conn
    monkeypatch.setattr(signal_engine, "get_db_connection", _fake_news_conn(rows))
    _, shock_score, _ = signal_engine.compute_finbert_sentiment(["AAPL"])["AAPL"]
    assert shock_score == 0.0
    assert _normalize_title("Apple's Q4 Earnings: Beat!") == "apple s q4 earnings beat"


def test_telegram_report_includes_action_plan_and_chunks_long_messages():
    report = {
        "macro": {"is_bull": True, "close": 520.0, "sma_200": 480.0, "headlines": [{"title": "Fed holds rates steady", "score": 0.4}]},
        "capital": {"effective_capital": 10000.0, "realized_pnl": 0.0, "available_cash": 10000.0, "open_positions": 0, "max_positions": 3},
        "portfolio": [],
        "radar": [{
            "symbol": "NVDA", "asset_type": "STOCK", "decision": "GÜÇLÜ AL", "decision_code": "STRONG_BUY",
            "score": 2.75, "close": 140.0,
            "history_context": {"status_label": "YENİ AL"},
            "top_news": [{"title": "NVDA AI chip demand surges", "score": 0.82}],
            "risk": {"stop_loss": 131.0, "partial_tp": 146.0, "take_profit": 155.0, "shares": 11.11, "position_usd": 1555.4},
        }],
        "warnings": [],
    }
    msg = format_report_message(report)
    assert "BUGUNUN AKSIYONLARI" in msg
    assert "YENİ AL" in msg
    assert "SL: $131.00" in msg and "TP1: $146.00" in msg and "TP2: $155.00" in msg
    assert "NVDA AI chip demand surges" in msg
    assert "Fed holds rates steady" in msg

    long_text = "\n".join(f"Satir {i}: " + ("X" * 80) for i in range(100))
    chunks = split_telegram_message(long_text, max_len=1000)
    assert len(chunks) > 5
    assert all(len(c) <= 1000 for c in chunks)


def test_new_chart_and_news_api_routes(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from api.app import create_app

    key = "test-key-0123456789abcdef"
    monkeypatch.setenv("API_KEY", key)
    monkeypatch.setenv("API_RUN_MIGRATIONS", "false")
    monkeypatch.setattr(services, "symbol_chart_data", lambda sym, days: {"symbol": sym, "days": 2, "prices": [], "history": [], "news": []})
    monkeypatch.setattr(services, "symbol_news", lambda sym, days, limit: [{"title": "Headline", "score": 0.5}])

    client = TestClient(create_app())
    headers = {"X-API-Key": key}
    r1 = client.get("/api/v1/symbols/nvda/chart?days=60", headers=headers)
    assert r1.status_code == 200 and r1.json()["symbol"] == "NVDA"
    r2 = client.get("/api/v1/news/nvda?days=7", headers=headers)
    assert r2.status_code == 200 and r2.json()["count"] == 1
    assert client.get("/api/v1/symbols/AA$/chart", headers=headers).status_code == 422
