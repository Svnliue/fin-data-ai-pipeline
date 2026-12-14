import os
import sys
from datetime import date, timedelta
import polars as pl

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from signal_engine import compute_technical_and_risk, generate_signal


def _build_synthetic_prices(symbol: str, days: int = 210, start_price: float = 100.0, step: float = 0.5) -> pl.DataFrame:
    base_date = date(2025, 1, 1)
    rows = []
    for i in range(days):
        close = start_price + (i * step)
        rows.append({
            "symbol": symbol,
            "price_date": base_date + timedelta(days=i),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000_000.0 + (i * 1000.0),
        })
    return pl.DataFrame(rows)


def test_technical_indicators_calculation():
    df = _build_synthetic_prices("AAPL", days=210, start_price=100.0, step=0.5)
    result = compute_technical_and_risk(df, symbols=["AAPL"], qqq_ret_20d=0.01)
    row = result.to_dicts()[0]

    assert row["symbol"] == "AAPL"
    assert row["sma_20"] is not None
    assert row["sma_50"] is not None
    assert row["sma_200"] is not None
    assert row["close"] > row["sma_20"] > row["sma_50"] > row["sma_200"]
    assert 0.0 <= row["rsi_14"] <= 100.0
    assert row["atr_14"] > 0.0


def test_macro_bear_regime_locks_stock_but_allows_commodity():
    row = {
        "close": 150.0,
        "sma_20": 145.0,
        "sma_50": 140.0,
        "sma_200": 130.0,
        "rsi_14": 60.0,
        "atr_14": 3.0,
        "vol_ratio": 1.5,
        "rs_vs_qqq_pct": 8.0,
    }
    decision_stock, _, _, _ = generate_signal(row, asset_type="STOCK", sentiment=0.80, is_macro_bull=False)
    decision_gold, _, _, _ = generate_signal(row, asset_type="COMMODITY", sentiment=0.80, is_macro_bull=False)

    assert "KİLİTLİ" in decision_stock
    assert decision_gold == "GÜÇLÜ AL"


def test_earnings_and_news_shock_guards():
    row = {
        "close": 100.0,
        "sma_20": 95.0,
        "sma_50": 90.0,
        "sma_200": 80.0,
        "rsi_14": 55.0,
        "atr_14": 4.0,
        "vol_ratio": 1.4,
        "rs_vs_qqq_pct": 6.0,
    }
    dec_earn, _, _, _ = generate_signal(row, asset_type="STOCK", sentiment=0.60, is_macro_bull=True, days_to_earnings=2)
    assert "Bilanço Koruması" in dec_earn

    # Şok: uç başlıklar + ortalama duyarlılık <= SHOCK_AVG_MAX -> şok aktif, stop sıkılaşır
    _, _, _, risk_shock = generate_signal(row, asset_type="STOCK", sentiment=-0.30, is_macro_bull=True, min_news_score=-0.85)
    assert risk_shock["shock_active"] is True
    assert risk_shock["stop_loss"] == 97.0

    # Aynı uç başlık ama ortalama kötü değil -> şok yok, AL sinyali engellenmez
    dec_ok, _, _, risk_ok = generate_signal(row, asset_type="STOCK", sentiment=-0.10, is_macro_bull=True, min_news_score=-0.85)
    assert risk_ok["shock_active"] is False
    assert dec_ok.startswith("AL")


def test_position_sizing_respects_max_cap():
    row = {
        "close": 100.0,
        "sma_20": 95.0,
        "sma_50": 90.0,
        "sma_200": 80.0,
        "rsi_14": 55.0,
        "atr_14": 0.25,
        "vol_ratio": 1.3,
        "rs_vs_qqq_pct": 5.0,
    }
    _, _, _, risk = generate_signal(
        row, asset_type="STOCK", sentiment=0.50, is_macro_bull=True,
        available_cash=10000.0, effective_capital=10000.0,
    )
    assert risk["shares"] == 25
    assert risk["position_usd"] <= 2500.0


def test_held_position_evaluation_take_profit_and_exit():
    from signal_engine import evaluate_held_position
    row_profit = {
        "close": 120.0,
        "sma_20": 115.0,
        "sma_50": 110.0,
        "sma_200": 100.0,
        "rsi_14": 65.0,
        "atr_14": 4.0,
        "vol_ratio": 1.3,
        "rs_vs_qqq_pct": 5.0,
    }
    pos = {"shares": 10.0, "entry_price": 100.0}
    dec, _, _, risk = evaluate_held_position(row_profit, pos, asset_type="STOCK", sentiment=0.40)
    assert "KÂR AL" in dec
    assert risk["pnl_usd"] == 200.0
    assert risk["pnl_pct"] == 20.0


def test_leveraged_max_hold_and_cash_limits():
    from signal_engine import evaluate_held_position, generate_signal
    row = {
        "close": 100.0,
        "sma_20": 95.0,
        "sma_50": 90.0,
        "sma_200": 80.0,
        "rsi_14": 60.0,
        "atr_14": 2.0,
        "vol_ratio": 1.3,
        "rs_vs_qqq_pct": 5.0,
    }
    # 11 gundur tutulan LEVERAGED urun volatility decay nedeniyle kapatilmali
    pos_old = {"shares": 10.0, "entry_price": 98.0, "entry_date": date.today() - timedelta(days=16)}
    dec_lev, _, _, _ = evaluate_held_position(row, pos_old, asset_type="LEVERAGED", sentiment=0.50)
    assert "LEVERAGED MAX SÜRE DOLDU" in dec_lev

    # 3/3 acik pozisyon doluyken yeni alim kilitlenmeli
    dec_cap, _, _, _ = generate_signal(row, asset_type="STOCK", sentiment=0.80, is_macro_bull=True, open_positions_count=3)
    assert "Max Açık Pozisyon Dolu" in dec_cap


def test_true_trailing_stop_never_decreases_and_scaled_out_flag():
    from signal_engine import evaluate_held_position
    row_drop = {
        "close": 103.0,
        "sma_20": 102.0,
        "sma_50": 95.0,
        "sma_200": 85.0,
        "rsi_14": 55.0,
        "atr_14": 3.0,
        "vol_ratio": 1.1,
        "rs_vs_qqq_pct": 3.0,
    }
    # Onceki stop 100.0 ise close=103, 2*ATR=6 -> aday stop 97.0 olsa bile stop 100.0'in altina dusmemeli
    pos = {"shares": 10.0, "entry_price": 95.0, "stop_loss": 100.0, "tp1": 102.0, "tp2": 115.0, "scaled_out": True}
    dec, _, _, risk = evaluate_held_position(row_drop, pos, asset_type="STOCK", sentiment=0.40)
    assert risk["stop_loss"] == 100.0
    assert "KISMİ KÂR AL" not in dec


def test_backtest_next_open_and_metrics():
    from backtest import _simulate_slice
    rows = []
    for i in range(60):
        px = 100.0 + (i * 0.5)
        rows.append({
            "open": px - 0.2,
            "high": px + 0.5,
            "low": px - 0.5,
            "close": px,
            "atr_14": 1.5,
            "sma_20": px - 2.0,
            "sma_50": px - 5.0,
            "sma_200": px - 10.0,
            "rsi_14": 58.0,
            "vol_ratio": 1.3,
            "rs_vs_qqq_pct": 4.0,
            "qqq_bull": True,
        })
    res = _simulate_slice(rows, asset_type="STOCK")
    assert res["return_pct"] > 0
    assert "profit_factor" in res
    assert "sharpe" in res
    assert "expectancy_usd" in res


def test_scheduler_nyse_holiday_detection():
    from datetime import date
    from scheduler import _is_nyse_holiday
    assert _is_nyse_holiday(date(2026, 7, 3)) is True
    assert _is_nyse_holiday(date(2026, 12, 25)) is True
    assert _is_nyse_holiday(date(2026, 11, 24)) is False


def test_buy_position_preserves_existing_watchlist_type(monkeypatch):
    import portfolio_cli
    executed_sql = []

    class DummyCursor:
        def __init__(self):
            self._last_query = ""
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def execute(self, query, params=None):
            self._last_query = query
            executed_sql.append((query.strip(), params))
        def fetchone(self):
            if "SUM(realized_pnl)" in self._last_query:
                return (0.0,)
            return None
        def fetchall(self):
            return []

    class DummyConn:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def cursor(self):
            return DummyCursor()
        def commit(self):
            pass

    add_called = {"count": 0}
    monkeypatch.setattr(portfolio_cli, "get_all_asset_map", lambda: {"IREX": "LEVERAGED"})
    monkeypatch.setattr(portfolio_cli, "add_symbol", lambda sym: add_called.__setitem__("count", add_called["count"] + 1))
    monkeypatch.setattr(portfolio_cli, "_get_latest_atr", lambda sym, px: 1.0)
    monkeypatch.setattr(portfolio_cli, "get_db_connection", lambda: DummyConn())

    portfolio_cli.buy_position("IREX", 10, 10.0, "2026-11-28")
    assert add_called["count"] == 0
    insert_calls = [p for q, p in executed_sql if "INSERT INTO portfolio_positions" in q]
    assert len(insert_calls) == 1
    assert insert_calls[0][4] == 8.5


def test_intraday_bar_filter_during_market_hours():
    from datetime import datetime, date
    from zoneinfo import ZoneInfo
    import polars as pl
    from fetch_prices import _filter_incomplete_intraday_bar

    ny_tz = ZoneInfo("America/New_York")
    # Cuma saat 11:30 ET (seans acik)
    now_open = datetime(2026, 11, 27, 11, 30, tzinfo=ny_tz)
    df = pl.DataFrame({
        "symbol": ["AAPL", "AAPL"],
        "price_date": [date(2026, 11, 26), date(2026, 11, 27)],
        "close_price": [350.0, 355.0],
    })
    filtered = _filter_incomplete_intraday_bar(df, now_ny=now_open)
    assert filtered.height == 1
    assert filtered["price_date"].max() == date(2026, 11, 26)


def test_circuit_breaker_triggers_on_drawdown():
    from signal_engine import evaluate_circuit_breaker
    triggered, reason = evaluate_circuit_breaker(effective_capital=8500.0, daily_pnl=0.0, base_capital=10000.0)
    assert triggered is True
    assert "Drawdown" in reason


def test_live_run_analysis_enforces_group_limit_and_keeps_risk_dict(monkeypatch):
    from datetime import date
    import polars as pl
    import signal_engine

    monkeypatch.setattr(signal_engine, "get_active_asset_map", lambda: {"NVDA": "STOCK"})
    monkeypatch.setattr(signal_engine, "get_all_asset_map", lambda: {"AAPL": "STOCK", "MSFT": "STOCK", "NVDA": "STOCK"})
    monkeypatch.setattr(signal_engine, "load_portfolio_positions", lambda: {
        "AAPL": {"shares": 5, "entry_price": 100.0, "stop_loss": 95.0, "partial_tp": 105.0, "take_profit": 115.0, "scaled_out": False, "entry_date": date(2026, 11, 20), "initial_atr": 2.0},
        "MSFT": {"shares": 5, "entry_price": 100.0, "stop_loss": 95.0, "partial_tp": 105.0, "take_profit": 115.0, "scaled_out": False, "entry_date": date(2026, 11, 20), "initial_atr": 2.0},
    })
    monkeypatch.setattr(signal_engine, "load_realized_pnl", lambda: 0.0)
    monkeypatch.setattr(signal_engine, "load_daily_realized_pnl", lambda: 0.0)
    monkeypatch.setattr(signal_engine, "load_prices_df", lambda: pl.DataFrame({"symbol": ["QQQ"], "price_date": [date(2026, 11, 27)], "close": [500.0]}))
    monkeypatch.setattr(signal_engine, "get_benchmark_metrics", lambda df: (True, 500.0, 480.0, 0.03))
    monkeypatch.setattr(signal_engine, "compute_finbert_sentiment", lambda syms: {"NVDA": (0.4, 0.1, 2)})
    monkeypatch.setattr(signal_engine, "get_days_to_earnings", lambda sym, atype: None)

    tech_rows = pl.DataFrame([
        {"symbol": "AAPL", "price_date": date(2026, 11, 27), "close": 102.0, "sma_20": 100.0, "sma_50": 98.0, "sma_200": 90.0, "rsi_14": 55.0, "atr_14": 2.0, "vol_ratio": 1.1, "rs_vs_qqq_pct": 2.0},
        {"symbol": "MSFT", "price_date": date(2026, 11, 27), "close": 102.0, "sma_20": 100.0, "sma_50": 98.0, "sma_200": 90.0, "rsi_14": 55.0, "atr_14": 2.0, "vol_ratio": 1.1, "rs_vs_qqq_pct": 2.0},
        {"symbol": "NVDA", "price_date": date(2026, 11, 27), "close": 150.0, "sma_20": 145.0, "sma_50": 140.0, "sma_200": 120.0, "rsi_14": 60.0, "atr_14": 3.0, "vol_ratio": 1.6, "rs_vs_qqq_pct": 6.0},
    ])
    monkeypatch.setattr(signal_engine, "compute_technical_and_risk", lambda df, syms, qqq_ret: tech_rows)

    res = signal_engine.run_analysis(persist=False)
    radar_list = res.get("radar") or res.get("radar_results") or []
    nvda = next(r for r in radar_list if r["symbol"] == "NVDA")
    assert "STOCK Grup Limiti Dolu 2/2" in nvda["decision"]
    assert nvda["risk"] is not None
    assert nvda["risk"]["shares"] == 0
    assert nvda["risk"]["position_usd"] == 0.0


def test_circuit_breaker_triggers_on_daily_loss():
    from signal_engine import evaluate_circuit_breaker
    triggered, reason = evaluate_circuit_breaker(effective_capital=9800.0, daily_pnl=-350.0, base_capital=10000.0)
    assert triggered is True
    assert "Gunluk Zarar" in reason


def test_backtest_exit_on_trend_breakdown():
    from backtest import _simulate_slice

    rows = []
    for i in range(30):
        if i < 6:
            px = 100.0 + (i * 0.3)
            sma20, sma50, rs = px - 2.0, px - 5.0, 4.0
        else:
            px = 101.5 - (2.0 * (i - 5))
            sma20, sma50, rs = px + 2.0, px + 5.0, -4.0
        rows.append({
            "price_date": date(2026, 1, 1) + timedelta(days=i),
            "open": px,
            "high": px + 0.5,
            "low": px - 0.5,
            "close": px,
            "atr_14": 2.0,
            "sma_20": sma20,
            "sma_50": sma50,
            "sma_200": 90.0,
            "rsi_14": 55.0,
            "vol_ratio": 1.3,
            "rs_vs_qqq_pct": rs,
            "macro_bull": True,
        })
    res = _simulate_slice(rows, asset_type="STOCK")
    assert res["trades"] == 1
    assert res["return_pct"] < 0


def test_advance_position_flags_trend_breakdown_exit():
    from backtest import _advance_position

    pos = {
        "shares": 10.0, "entry_price": 100.0, "entry_date": date(2026, 1, 1),
        "initial_atr": 2.0, "stop_loss": 90.0, "tp1": 103.0, "tp2": 107.0,
        "scaled_out": False, "realized_partial": 0.0, "entry_fee": 1.0, "pending": None,
    }
    row = {
        "price_date": date(2026, 1, 5), "open": 99.0, "high": 99.5, "low": 98.0, "close": 98.5,
        "sma_20": 101.0, "sma_50": 103.0, "sma_200": 80.0, "rsi_14": 45.0,
        "atr_14": 2.0, "vol_ratio": 1.0, "rs_vs_qqq_pct": -4.0,
    }
    # Kapanista canli motor "trend bozuldu" der -> ertesi acilista cikis planlanir
    new_pos, cash_delta, pnl = _advance_position(pos, row, date(2026, 1, 5), "STOCK")
    assert new_pos is not None
    assert new_pos["pending"] == "FULL"
    assert pnl is None

    next_row = {**row, "price_date": date(2026, 1, 6), "open": 98.0, "low": 97.0, "close": 97.5}
    closed, proceeds, pnl = _advance_position(new_pos, next_row, date(2026, 1, 6), "STOCK")
    assert closed is None
    assert proceeds > 0
    assert pnl < 0


def test_backtest_portfolio_respects_group_limit():
    from backtest import run_portfolio_simulation, MAX_SAME_GROUP_POSITIONS

    def make_rows(base: float) -> list[dict]:
        rows = []
        for i in range(40):
            px = base + (i * 0.5)
            rows.append({
                "price_date": date(2026, 1, 1) + timedelta(days=i),
                "open": px - 0.2, "high": px + 0.5, "low": px - 0.5, "close": px,
                "atr_14": 1.5, "sma_20": px - 2.0, "sma_50": px - 5.0, "sma_200": px - 10.0,
                "rsi_14": 58.0, "vol_ratio": 1.3, "rs_vs_qqq_pct": 4.0, "macro_bull": True,
            })
        return rows

    prepared = {sym: make_rows(100.0 + k) for k, sym in enumerate(["AAA", "BBB", "CCC"])}
    asset_map = {sym: "STOCK" for sym in prepared}
    res = run_portfolio_simulation(prepared, asset_map)
    assert res["total_trades"] >= 1
    assert res["max_concurrent_positions"] <= MAX_SAME_GROUP_POSITIONS


def test_portfolio_cli_sell_calculates_realized_pnl(monkeypatch):
    import portfolio_cli

    executed_queries = []

    class DummyCursor:
        def __init__(self):
            self._step = 0
        def execute(self, sql, params=None):
            executed_queries.append((sql.strip(), params))
        def fetchone(self):
            from datetime import date
            return (10.0, 100.0, date(2026, 11, 20))
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    class DummyConn:
        def cursor(self):
            return DummyCursor()
        def commit(self):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

    monkeypatch.setattr(portfolio_cli, "get_db_connection", lambda: DummyConn())
    res = portfolio_cli.sell_position("AAPL", 10.0, 115.0)
    trade_inserts = [p for sql, p in executed_queries if "INSERT INTO trades" in sql]
    assert len(trade_inserts) == 1
    # Brut $150.0 - cift yonlu komisyon ((100+115)*10*0.001 = $2.15) = $147.85
    assert res["gross_pnl"] == 150.0
    assert res["commission"] == 2.15
    assert float(trade_inserts[0][4]) == 147.85

    # Komisyonsuz secenekle brut == net
    executed_queries.clear()
    res_zero = portfolio_cli.sell_position("AAPL", 10.0, 115.0, commission_rate=0.0)
    assert res_zero["realized_pnl"] == 150.0


def test_format_report_message_renders_portfolio_positions():
    from notifier import format_report_message

    sample_report = {
        "macro": {"is_bull": True, "close": 520.0, "sma_200": 480.0},
        "capital": {
            "effective_capital": 10250.0,
            "realized_pnl": 250.0,
            "available_cash": 6000.0,
            "open_positions": 1,
            "max_positions": 3,
        },
        "portfolio": [
            {
                "symbol": "NVDA",
                "decision": "TUT (TRAIL SL AKTIF)",
                "close": 148.50,
                "risk": {
                    "pnl_pct": 12.50,
                    "stop_loss": 139.00,
                    "partial_tp": 152.00,
                },
            }
        ],
        "radar": [],
        "warnings": ["Fiyat gecikmesi uyarisi"],
    }

    msg = format_report_message(sample_report)
    assert "Pozisyon: 1/3" in msg
    assert "NVDA: TUT (TRAIL SL AKTIF)" in msg
    assert "$148.50" in msg
    assert "+12.50%" in msg
    assert "$139.00" in msg
    assert "$152.00" in msg
    assert "Fiyat gecikmesi uyarisi" in msg


def test_price_diff_shock_guard_triggers():
    from signal_engine import generate_signal

    row = {
        "close": 105.0,
        "sma_20": 100.0,
        "sma_50": 95.0,
        "sma_200": 85.0,
        "rsi_14": 58.0,
        "atr_14": 3.0,
        "vol_ratio": 2.6,
        "rs_vs_qqq_pct": 4.0,
        "price_diff": -8.5,
    }
    decision, _, _, risk = generate_signal(row, "STOCK", 0.0, True)
    assert "Hacim/Fiyat Şoku" in decision
    assert risk["shock_active"] is True


def test_get_days_to_earnings_survives_yahoo_error(monkeypatch):
    import signal_engine

    class BoomTicker:
        def __init__(self, symbol):
            pass

        @property
        def calendar(self):
            raise RuntimeError("Yahoo hatasi")

    monkeypatch.setattr(signal_engine.yf, "Ticker", BoomTicker)
    assert signal_engine.get_days_to_earnings("AAPL", "STOCK") is None


def test_watchlist_add_preserves_existing_type(monkeypatch):
    import watchlist_cli

    executed = []

    class DummyCursor:
        def __init__(self):
            self._last = ""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, sql, params=None):
            self._last = sql
            executed.append((sql.strip(), params))

        def fetchone(self):
            if "SELECT asset_type" in self._last:
                return ("LEVERAGED",)
            return None

    class DummyConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def cursor(self):
            return DummyCursor()

        def commit(self):
            pass

    def _fail_detect(sym):
        raise AssertionError("Mevcut sembol icin Yahoo tespiti calismamali")

    monkeypatch.setattr(watchlist_cli, "get_db_connection", lambda: DummyConn())
    monkeypatch.setattr(watchlist_cli, "detect_asset_type", _fail_detect)

    watchlist_cli.add_symbol("IREX")
    inserts = [p for sql, p in executed if "INSERT INTO watchlist" in sql]
    assert len(inserts) == 1
    assert inserts[0] == ("IREX", "LEVERAGED")


def test_volume_direction_penalizes_high_volume_down_day():
    row_down = {
        "close": 105.0,
        "sma_20": 100.0,
        "sma_50": 95.0,
        "sma_200": 85.0,
        "rsi_14": 55.0,
        "atr_14": 3.0,
        "vol_ratio": 1.6,
        "rs_vs_qqq_pct": 0.0,
        "price_diff": -2.0,
    }
    _, score_down, reasons_down, _ = generate_signal(row_down, "STOCK", 0.0, True)
    assert score_down == 1.0  # +1.5 trend - 0.5 high-volume selling day
    assert any("satıcı hacim" in r for r in reasons_down)


def test_falling_knife_rsi_oversold_does_not_reward_downtrend():
    row_knife = {
        "close": 80.0,
        "sma_20": 90.0,
        "sma_50": 100.0,
        "sma_200": 110.0,
        "rsi_14": 28.0,
        "atr_14": 3.0,
        "vol_ratio": 1.0,
        "rs_vs_qqq_pct": -5.0,
        "price_diff": -1.5,
    }
    decision, score, reasons, _ = generate_signal(row_knife, "LEVERAGED", 0.0, True)
    assert score < 0
    assert not decision.startswith(("AL", "GÜÇLÜ AL"))
    assert any("tepki kilidi" in r for r in reasons)


def test_radar_prioritizes_higher_confidence_score_over_alphabetical(monkeypatch):
    import signal_engine

    monkeypatch.setattr(signal_engine, "get_active_asset_map", lambda: {"AAPL": "STOCK", "NVDA": "STOCK", "MSFT": "STOCK"})
    monkeypatch.setattr(signal_engine, "get_all_asset_map", lambda: {"AAPL": "STOCK", "NVDA": "STOCK", "MSFT": "STOCK"})
    monkeypatch.setattr(signal_engine, "load_portfolio_positions", lambda: {})
    monkeypatch.setattr(signal_engine, "load_realized_pnl", lambda: 0.0)
    monkeypatch.setattr(signal_engine, "load_daily_realized_pnl", lambda: 0.0)
    monkeypatch.setattr(signal_engine, "load_prices_df", lambda: pl.DataFrame({"symbol": ["QQQ"], "price_date": [date(2026, 11, 27)], "close": [500.0]}))
    monkeypatch.setattr(signal_engine, "get_benchmark_metrics", lambda df: (True, 500.0, 480.0, 0.03))
    monkeypatch.setattr(signal_engine, "compute_finbert_sentiment", lambda syms: {"AAPL": (0.0, 0.0, 0), "MSFT": (0.0, 0.0, 0), "NVDA": (0.6, 0.2, 3)})
    monkeypatch.setattr(signal_engine, "get_days_to_earnings", lambda sym, atype: None)

    tech_rows = pl.DataFrame([
        {"symbol": "AAPL", "price_date": date(2026, 11, 27), "close": 150.0, "sma_20": 145.0, "sma_50": 140.0, "sma_200": 130.0, "rsi_14": 55.0, "atr_14": 3.0, "vol_ratio": 1.0, "rs_vs_qqq_pct": 0.0, "price_diff": 0.5, "adx_14": 22.0},
        {"symbol": "MSFT", "price_date": date(2026, 11, 27), "close": 200.0, "sma_20": 195.0, "sma_50": 190.0, "sma_200": 170.0, "rsi_14": 55.0, "atr_14": 3.0, "vol_ratio": 1.4, "rs_vs_qqq_pct": 3.0, "price_diff": 1.5, "adx_14": 26.0},
        {"symbol": "NVDA", "price_date": date(2026, 11, 27), "close": 140.0, "sma_20": 135.0, "sma_50": 130.0, "sma_200": 110.0, "rsi_14": 55.0, "atr_14": 3.0, "vol_ratio": 1.5, "rs_vs_qqq_pct": 5.0, "price_diff": 2.0, "adx_14": 30.0},
    ])
    monkeypatch.setattr(signal_engine, "compute_technical_and_risk", lambda df, syms, qqq_ret: tech_rows)

    res = signal_engine.run_analysis(persist=False, check_stale=False)
    by_sym = {r["symbol"]: r for r in res["radar"]}
    assert by_sym["NVDA"]["decision"] == "GÜÇLÜ AL"
    assert by_sym["MSFT"]["decision"] == "AL"
    assert "STOCK Grup Limiti Dolu" in by_sym["AAPL"]["decision"]


def test_stale_bar_check_locks_old_data():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from signal_engine import check_bar_freshness

    ny_now = datetime(2026, 11, 29, 12, 0, tzinfo=ZoneInfo("America/New_York"))
    stale, reason = check_bar_freshness(date(2026, 11, 20), date(2026, 11, 27), now_ny=ny_now)
    assert stale is True
    assert "Bayat Veri Kilidi" in reason

    fresh, _ = check_bar_freshness(date(2026, 11, 27), date(2026, 11, 27), now_ny=ny_now)
    assert fresh is False


def test_adx_14_is_computed_in_indicators():
    df = _build_synthetic_prices("NVDA", days=60, start_price=100.0, step=1.0)
    result = compute_technical_and_risk(df, symbols=["NVDA"], qqq_ret_20d=0.01)
    row = result.to_dicts()[0]
    assert row["adx_14"] is not None
    assert 0.0 <= row["adx_14"] <= 100.0


def test_classify_decision_extracts_code_and_lock_reasons():
    from signal_engine import classify_decision

    assert classify_decision("GÜÇLÜ AL") == ("STRONG_BUY", [])
    assert classify_decision("[PORTFÖY] KISMİ KÂR AL (%50 SAT + STOP MALİYETE ÇEKİLDİ)") == ("PARTIAL_EXIT", [])
    code, locks = classify_decision("BEKLE (KİLİTLİ: QQQ < SMA200 Makro Ayı Rejimi + Bilanço Koruması (2 gün kaldı))")
    assert code == "LOCKED"
    assert locks == ["QQQ < SMA200 Makro Ayı Rejimi", "Bilanço Koruması (2 gün kaldı)"]


def test_query_financial_rag_service_returns_structured_dict(monkeypatch):
    import rag_query

    monkeypatch.setattr(rag_query, "get_embedding_model", lambda: object())
    monkeypatch.setattr(rag_query, "get_price_summary", lambda sym: {"symbol": sym, "end_close": 140.0})
    monkeypatch.setattr(rag_query, "get_recent_signals_context", lambda sym, limit=5: [{"signal_date": "2026-12-12", "decision": "AL", "decision_code": "BUY", "score": 2.0, "close": 140.0, "stop_loss": 131.0, "take_profit": 155.0, "sentiment": 0.3}])
    monkeypatch.setattr(rag_query, "semantic_news_search", lambda model, q, symbol=None, top_k=3: [{"symbol": symbol, "title": "NVDA AI chip demand", "similarity": 0.89}])

    res = rag_query.query_financial_rag("chip demand?", symbol="nvda", top_k=2)
    assert res["symbol"] == "NVDA"
    assert res["price_summary"]["end_close"] == 140.0
    assert res["latest_signal"]["decision_code"] == "BUY"
    assert "NVDA" in res["guidance"]
    assert len(res["news"]) == 1


def test_exit_reason_is_recorded_for_trend_breakdown():
    from backtest import _advance_position

    pos = {
        "shares": 10.0, "entry_price": 100.0, "entry_date": date(2026, 1, 1),
        "initial_atr": 2.0, "stop_loss": 90.0, "tp1": 103.0, "tp2": 107.0,
        "scaled_out": False, "realized_partial": 0.0, "entry_fee": 1.0, "pending": None,
    }
    row = {
        "price_date": date(2026, 1, 5), "open": 99.0, "high": 99.5, "low": 98.0, "close": 98.5,
        "sma_20": 101.0, "sma_50": 103.0, "sma_200": 80.0, "rsi_14": 45.0,
        "atr_14": 2.0, "vol_ratio": 1.0, "rs_vs_qqq_pct": -4.0,
    }
    new_pos, _, _ = _advance_position(pos, row, date(2026, 1, 5), "STOCK")
    assert new_pos["pending"] == "FULL"
    assert new_pos["pending_reason"] == "Trend/momentum bozulmasi"

    next_row = {**row, "price_date": date(2026, 1, 6), "open": 98.0, "low": 97.0, "close": 97.5}
    held = new_pos
    closed, _, _ = _advance_position(held, next_row, date(2026, 1, 6), "STOCK")
    assert closed is None
    assert held["exit_reason"] == "Trend/momentum bozulmasi"


def test_exit_reason_intraday_stop_loss():
    from backtest import _advance_position

    pos = {
        "shares": 10.0, "entry_price": 100.0, "entry_date": date(2026, 1, 1),
        "initial_atr": 2.0, "stop_loss": 95.0, "tp1": 103.0, "tp2": 107.0,
        "scaled_out": False, "realized_partial": 0.0, "entry_fee": 1.0, "pending": None,
    }
    row = {
        "price_date": date(2026, 1, 3), "open": 99.0, "high": 99.5, "low": 94.0, "close": 96.0,
        "sma_20": 98.0, "sma_50": 97.0, "sma_200": 80.0, "rsi_14": 45.0,
        "atr_14": 2.0, "vol_ratio": 1.0, "rs_vs_qqq_pct": 0.0,
    }
    closed, proceeds, pnl = _advance_position(pos, row, date(2026, 1, 3), "STOCK")
    assert closed is None
    assert pos["exit_reason"] == "Stop-loss (gun ici/gap)"
    assert pnl < 0


def test_buy_hold_stats_return_and_drawdown():
    from backtest import buy_hold_stats

    res = buy_hold_stats([100.0, 120.0, 90.0, 110.0])
    assert res["return_pct"] == 10.0
    assert res["max_dd_pct"] == -25.0
    assert buy_hold_stats([100.0]) == {"return_pct": 0.0, "max_dd_pct": 0.0}


def test_split_prepared_by_date_uses_common_cut_date():
    from backtest import split_prepared_by_date

    def rows(start_offset: int, n: int) -> list[dict]:
        return [{"price_date": date(2025, 1, 1) + timedelta(days=start_offset + i), "close": 100.0 + i} for i in range(n)]

    prepared = {"LONG": rows(0, 100), "SHORT": rows(40, 60)}
    train, test, cut = split_prepared_by_date(prepared, ratio=0.70)
    assert cut == date(2025, 1, 1) + timedelta(days=70)
    for sym_rows in train.values():
        assert all(r["price_date"] < cut for r in sym_rows)
    for sym_rows in test.values():
        assert all(r["price_date"] >= cut for r in sym_rows)
    assert "SHORT" in train and "SHORT" in test


def test_summarize_exit_reasons_groups_and_sums():
    from backtest import _summarize_exit_reasons

    out = _summarize_exit_reasons([("A", 10.0), ("A", -4.0), ("B", 5.0)])
    assert out["A"]["trades"] == 2
    assert out["A"]["total_pnl"] == 6.0
    assert out["A"]["win_rate"] == 50.0
    assert out["B"]["avg_pnl"] == 5.0


def test_portfolio_simulation_reports_exit_reasons_and_dates():
    from backtest import run_portfolio_simulation

    def make_rows(base: float) -> list[dict]:
        rows = []
        for i in range(40):
            px = base + (i * 0.5)
            rows.append({
                "price_date": date(2026, 1, 1) + timedelta(days=i),
                "open": px - 0.2, "high": px + 0.5, "low": px - 0.5, "close": px,
                "atr_14": 1.5, "sma_20": px - 2.0, "sma_50": px - 5.0, "sma_200": px - 10.0,
                "rsi_14": 58.0, "vol_ratio": 1.3, "rs_vs_qqq_pct": 4.0, "price_diff": 0.5,
                "adx_14": 28.0, "macro_bull": True,
            })
        return rows

    prepared = {"AAA": make_rows(100.0), "BBB": make_rows(101.0)}
    res = run_portfolio_simulation(prepared, {"AAA": "STOCK", "BBB": "STOCK"})
    assert res["start_date"] == date(2026, 1, 1)
    assert res["end_date"] == date(2026, 2, 9)
    assert sum(v["trades"] for v in res["exit_reasons"].values()) == res["total_trades"]


def test_circuit_breaker_rolling_peak_does_not_floor_to_base_capital():
    from signal_engine import evaluate_circuit_breaker

    # Sermaye tabanin altinda ama yakin tepeye gore dusus kucuk: kilit OLMAMALI
    triggered, _ = evaluate_circuit_breaker(9500.0, 0.0, base_capital=10000.0, peak_capital=9700.0)
    assert triggered is False
    # Yakin tepeye gore %13+ dusus: kilit OLMALI ve pencere notu gorunmeli
    triggered, reason = evaluate_circuit_breaker(9500.0, 0.0, base_capital=10000.0, peak_capital=11000.0)
    assert triggered is True
    assert "Drawdown" in reason and "gun" in reason


def test_load_peak_equity_returns_zero_on_db_error(monkeypatch):
    import signal_engine

    def boom():
        raise RuntimeError("db yok")

    monkeypatch.setattr(signal_engine, "get_db_connection", boom)
    assert signal_engine.load_peak_equity() == 0.0


def test_buy_score_threshold_is_configurable(monkeypatch):
    import signal_engine

    row = {
        "close": 105.0, "sma_20": 100.0, "sma_50": 95.0, "sma_200": 85.0,
        "rsi_14": 58.0, "atr_14": 3.0, "vol_ratio": 1.0, "rs_vs_qqq_pct": 4.0,
        "price_diff": 1.0, "adx_14": 25.0,
    }
    decision, _, _, _ = signal_engine.generate_signal(row, "STOCK", 0.0, True)
    assert decision in ("AL", "GÜÇLÜ AL")

    monkeypatch.setattr(signal_engine, "BUY_SCORE_THRESHOLD", 100.0)
    monkeypatch.setattr(signal_engine, "STRONG_BUY_SCORE_THRESHOLD", 100.0)
    decision, _, _, _ = signal_engine.generate_signal(row, "STOCK", 0.0, True)
    assert decision.startswith("GİRİŞ UYGUN DEĞİL")


def test_runner_mode_skips_tp2_after_scale_out(monkeypatch):
    import signal_engine

    position = {
        "shares": 5.0, "entry_price": 100.0, "entry_date": date(2026, 1, 1),
        "initial_atr": 2.0, "stop_loss": 100.2, "tp1": 104.0, "tp2": 110.0,
        "scaled_out": True,
    }
    row = {
        "price_date": date(2026, 1, 10), "close": 112.0, "sma_20": 108.0, "sma_50": 104.0,
        "sma_200": 90.0, "rsi_14": 62.0, "atr_14": 2.0, "vol_ratio": 1.0,
        "rs_vs_qqq_pct": 3.0, "price_diff": 1.0, "adx_14": 28.0,
    }
    monkeypatch.setattr(signal_engine, "RUNNER_AFTER_TP1", False)
    decision, _, _, _ = signal_engine.evaluate_held_position(row, position, "STOCK", 0.0, as_of_date=date(2026, 1, 10))
    assert decision.startswith("KÂR AL VE KAPAT")

    monkeypatch.setattr(signal_engine, "RUNNER_AFTER_TP1", True)
    decision, _, _, _ = signal_engine.evaluate_held_position(row, position, "STOCK", 0.0, as_of_date=date(2026, 1, 10))
    assert decision.startswith("TUT")


def test_portfolio_simulation_reports_exposure_metrics():
    from backtest import run_portfolio_simulation

    rows = []
    for i in range(40):
        px = 100.0 + (i * 0.5)
        rows.append({
            "price_date": date(2026, 1, 1) + timedelta(days=i),
            "open": px - 0.2, "high": px + 0.5, "low": px - 0.5, "close": px,
            "atr_14": 1.5, "sma_20": px - 2.0, "sma_50": px - 5.0, "sma_200": px - 10.0,
            "rsi_14": 58.0, "vol_ratio": 1.3, "rs_vs_qqq_pct": 4.0, "price_diff": 0.5,
            "adx_14": 28.0, "macro_bull": True,
        })
    res = run_portfolio_simulation({"AAA": rows}, {"AAA": "STOCK"})
    assert 0.0 < res["avg_exposure_pct"] <= 100.0
    assert 0.0 < res["days_in_market_pct"] <= 100.0

    empty = run_portfolio_simulation({"AAA": [dict(r, rsi_14=99.0, sma_20=r["close"] + 5.0) for r in rows]}, {"AAA": "STOCK"})
    assert empty["avg_exposure_pct"] == 0.0


def test_frozen_exit_profile_values():
    from config import ASSET_PROFILES

    for key in ("STOCK", "COMMODITY", "SECTOR_ETF"):
        assert ASSET_PROFILES[key]["sl_atr"] == 3.0
        assert ASSET_PROFILES[key]["tp1_atr"] == 2.0
        assert ASSET_PROFILES[key]["tp2_atr"] == 5.0


# ---------- Haber şoku: tek kötü başlık şok sayılmaz ----------
def _fake_news_conn(rows):
    from contextlib import contextmanager

    class Cur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *a, **k):
            pass

        def fetchall(self):
            return rows

    class Conn:
        def cursor(self):
            return Cur()

        def commit(self):
            pass

    @contextmanager
    def fake():
        yield Conn()

    return fake


def _news(sym, scores_and_age_days, start_id=1):
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    return [
        (start_id + i, sym, "t", "c", score, now - timedelta(days=age))
        for i, (score, age) in enumerate(scores_and_age_days)
    ]


def test_single_bad_headline_does_not_trigger_shock(monkeypatch):
    import signal_engine

    rows = _news("AAPL", [(-0.9, 0.5), (0.2, 1.0), (0.1, 2.0)])
    monkeypatch.setattr(signal_engine, "get_db_connection", _fake_news_conn(rows))
    _, shock_score, _ = signal_engine.compute_finbert_sentiment(["AAPL"])["AAPL"]
    assert shock_score > signal_engine.SHOCK_NEWS_THRESHOLD


def test_three_bad_recent_headlines_trigger_shock(monkeypatch):
    import signal_engine

    rows = _news("TSLA", [(-0.9, 0.5), (-0.8, 1.0), (-0.85, 1.5), (0.2, 2.0)])
    monkeypatch.setattr(signal_engine, "get_db_connection", _fake_news_conn(rows))
    _, shock_score, _ = signal_engine.compute_finbert_sentiment(["TSLA"])["TSLA"]
    assert shock_score <= signal_engine.SHOCK_NEWS_THRESHOLD


def test_old_bad_headlines_outside_window_do_not_trigger_shock(monkeypatch):
    import signal_engine

    rows = _news("NVDA", [(-0.9, 5.0), (-0.9, 6.0), (0.3, 0.5)])
    monkeypatch.setattr(signal_engine, "get_db_connection", _fake_news_conn(rows))
    _, shock_score, n = signal_engine.compute_finbert_sentiment(["NVDA"])["NVDA"]
    assert shock_score == 0.0 and n == 3


def test_two_bad_headlines_not_enough_for_shock(monkeypatch):
    import signal_engine

    rows = _news("AMD", [(-0.9, 0.5), (-0.8, 1.0), (0.2, 2.0)])
    monkeypatch.setattr(signal_engine, "get_db_connection", _fake_news_conn(rows))
    _, shock_score, _ = signal_engine.compute_finbert_sentiment(["AMD"])["AMD"]
    assert shock_score > signal_engine.SHOCK_NEWS_THRESHOLD


def test_routine_sector_update_headlines_are_ignored_for_shock(monkeypatch):
    import signal_engine
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    rows = [
        (i, "XLK", "Sector Update: Tech Stocks Fall Late Afternoon", "c", -0.97, now - timedelta(days=0.2 * i))
        for i in range(1, 5)
    ]
    monkeypatch.setattr(signal_engine, "get_db_connection", _fake_news_conn(rows))
    _, shock_score, n = signal_engine.compute_finbert_sentiment(["XLK"])["XLK"]
    assert shock_score == 0.0 and n == 4


def test_extreme_headlines_with_positive_average_do_not_lock():
    row = {
        "close": 100.0, "sma_20": 98.0, "sma_50": 95.0, "sma_200": 90.0,
        "rsi_14": 55.0, "atr_14": 4.0, "adx_14": 30.0, "vol_ratio": 1.4,
        "rs_vs_qqq_pct": 6.0, "price_diff": 0.5,
    }
    dec, _, _, risk = generate_signal(row, asset_type="STOCK", sentiment=0.20, is_macro_bull=True, min_news_score=-0.90)
    assert "Haber Şoku" not in dec and risk["shock_active"] is False


# ---------- Aşırı oynaklık koruması ----------
def _strong_row(close: float, atr: float) -> dict:
    return {
        "close": close, "sma_20": close * 0.95, "sma_50": close * 0.90, "sma_200": close * 0.80,
        "rsi_14": 55.0, "atr_14": atr, "adx_14": 30.0, "vol_ratio": 1.4, "rs_vs_qqq_pct": 6.0, "price_diff": 0.5,
    }


def test_extreme_volatility_blocks_new_entry_even_with_high_score():
    dec, score, reasons, risk = generate_signal(_strong_row(10.0, 4.2), asset_type="STOCK", sentiment=0.0, is_macro_bull=True)
    assert score >= 1.5
    assert dec.startswith("GİRİŞ UYGUN DEĞİL") and "AŞIRI OYNAK" in dec
    assert risk["atr_pct"] == 42.0
    assert any("Aşırı oynak" in r for r in reasons)


def test_normal_volatility_does_not_trigger_guard():
    dec, _, _, risk = generate_signal(_strong_row(100.0, 4.0), asset_type="STOCK", sentiment=0.0, is_macro_bull=True)
    assert "AŞIRI OYNAK" not in dec and risk["atr_pct"] == 4.0
    assert dec.startswith("AL") or dec.startswith("GÜÇLÜ AL")


def test_volatility_guard_threshold_is_configurable(monkeypatch):
    import signal_engine

    monkeypatch.setattr(signal_engine, "MAX_ATR_PCT", 3.0)
    dec, _, _, _ = generate_signal(_strong_row(100.0, 4.0), asset_type="STOCK", sentiment=0.0, is_macro_bull=True)
    assert "AŞIRI OYNAK" in dec


# ---------- Yetersiz haberde duyarlılık nötr ----------
def test_sentiment_neutral_when_too_few_headlines(monkeypatch):
    import signal_engine

    rows = _news("AAPL", [(-0.9, 0.5), (-0.8, 1.0)])
    monkeypatch.setattr(signal_engine, "get_db_connection", _fake_news_conn(rows))
    avg, _, n = signal_engine.compute_finbert_sentiment(["AAPL"])["AAPL"]
    assert avg == 0.0 and n == 2


def test_sentiment_used_when_enough_headlines(monkeypatch):
    import signal_engine

    rows = _news("AAPL", [(-0.9, 0.5), (-0.8, 1.0), (-0.7, 1.5)])
    monkeypatch.setattr(signal_engine, "get_db_connection", _fake_news_conn(rows))
    avg, _, n = signal_engine.compute_finbert_sentiment(["AAPL"])["AAPL"]
    assert avg < -0.5 and n == 3


def test_news_min_headlines_is_configurable(monkeypatch):
    import signal_engine

    monkeypatch.setattr(signal_engine, "NEWS_MIN_HEADLINES", 1)
    rows = _news("AAPL", [(-0.9, 0.5)])
    monkeypatch.setattr(signal_engine, "get_db_connection", _fake_news_conn(rows))
    avg, _, _ = signal_engine.compute_finbert_sentiment(["AAPL"])["AAPL"]
    assert avg < -0.5


def _import_scheduler(monkeypatch):
    import sys, types
    if "schedule" not in sys.modules:
        monkeypatch.setitem(sys.modules, "schedule", types.ModuleType("schedule"))
    import scheduler
    return scheduler


def test_scheduler_catch_up_logic(monkeypatch):
    from datetime import date, datetime
    sch = _import_scheduler(monkeypatch)
    ny = sch.NY_TZ
    # Cumartesi: son tamamlanan seans Cuma
    sat = datetime(2026, 12, 5, 12, 0, tzinfo=ny)
    assert sch.last_completed_session(sat) == date(2026, 12, 4)
    # Pazartesi 10:00 (16:15 oncesi): hala Cuma
    mon_morning = datetime(2026, 12, 7, 10, 0, tzinfo=ny)
    assert sch.last_completed_session(mon_morning) == date(2026, 12, 4)
    # Pazartesi 17:00: Pazartesi
    mon_eve = datetime(2026, 12, 7, 17, 0, tzinfo=ny)
    assert sch.last_completed_session(mon_eve) == date(2026, 12, 7)
    # Tatil: 25 Aralik Cuma kapali -> 24 Aralik
    xmas = datetime(2026, 12, 26, 12, 0, tzinfo=ny)
    assert sch.last_completed_session(xmas) == date(2026, 12, 24)

    assert sch.needs_catch_up(date(2026, 12, 3), sat) is True
    assert sch.needs_catch_up(date(2026, 12, 4), sat) is False
    assert sch.needs_catch_up(None, sat) is True
    assert sch.needs_catch_up(date(2026, 12, 4), mon_morning) is False


def test_scheduler_catch_up_runs_pipeline_once(monkeypatch):
    from datetime import date
    sch = _import_scheduler(monkeypatch)
    calls = []
    monkeypatch.setattr(sch, "run_full_pipeline", lambda **kw: calls.append(kw))
    monkeypatch.setattr(sch, "_latest_signal_date", lambda: date(2000, 1, 3))
    sch.catch_up_if_missed()
    assert len(calls) == 1 and calls[0]["notify"] is True

    calls.clear()
    monkeypatch.setattr(sch, "_latest_signal_date", lambda: date(2999, 1, 1))
    sch.catch_up_if_missed()
    assert calls == []

    def boom():
        raise RuntimeError("db yok")
    monkeypatch.setattr(sch, "_latest_signal_date", boom)
    sch.catch_up_if_missed()  # hata yutulmali
    assert calls == []


def test_forward_returns_basic_and_insufficient_bars():
    from signal_engine import forward_returns
    assert forward_returns(100.0, [101, 102, 103, 104, 110]) == (10.0, None)
    assert forward_returns(100.0, [100] * 9 + [90]) == (0.0, -10.0)
    assert forward_returns(100.0, [101, 102]) == (None, None)


def test_evaluate_outcomes_uses_adjusted_entry_after_reverse_split(monkeypatch):
    import signal_engine

    class Cur:
        def __init__(self):
            self.last = ""
            self.params = None
            self.updates = []
        def execute(self, q, params=None):
            self.last, self.params = q, params
            if "UPDATE signal_history" in q:
                self.updates.append(params)
        def fetchall(self):
            if "FROM signal_history" in self.last:
                # saklanan giris 1.02 (bolunme oncesi olcek)
                return [(1, "IREX", "2026-11-27", 1.02)]
            return [(13.0,), (14.0,), (15.0,), (16.0,), (14.52,)]
        def fetchone(self):
            return (12.24,)  # duzeltilmis giris kapanisi
        def __enter__(self): return self
        def __exit__(self, *a): return False

    cur = Cur()

    class Conn:
        def cursor(self): return cur
        def commit(self): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(signal_engine, "get_db_connection", lambda: Conn())
    assert signal_engine.evaluate_signal_outcomes() == 1
    out_5 = cur.updates[0][0]
    assert abs(out_5 - 18.63) < 0.01  # (14.52-12.24)/12.24, 1196% degil
