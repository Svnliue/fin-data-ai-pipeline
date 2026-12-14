"""
API okuma servisleri: sadece veritabanı sorguları ve sade Python yapıları döndürür (FastAPI'den bağımsız, test edilebilir).
Yazma işlemleri (watchlist/portföy) portfolio_cli ve watchlist_cli içindeki doğrulamalı fonksiyonları kullanır.
"""
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import polars as pl

from api.settings import API_VERSION
from app_state import load_state
from config import BENCHMARK_SYMBOL, PORTFOLIO_CAPITAL, MAX_OPEN_POSITIONS
from db import get_db_connection
from indicators import add_technical_indicators
from market_calendar import is_trading_day, trading_days_between


def _iso(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)


def _f(value) -> float | None:
    return float(value) if value is not None else None


# ----------------------------------------------------------------------------------------------
# Durum
# ----------------------------------------------------------------------------------------------
def compute_regime(closes_desc: list[float]) -> dict:
    """closes_desc: en yeniden eskiye kapanışlar. 200'den azsa rejim hesaplanamaz."""
    if len(closes_desc) < 200:
        return {"benchmark": BENCHMARK_SYMBOL, "available": False}
    window = closes_desc[:200]
    close = float(window[0])
    sma = sum(float(c) for c in window) / 200.0
    return {
        "benchmark": BENCHMARK_SYMBOL,
        "available": True,
        "close": round(close, 2),
        "sma_200": round(sma, 2),
        "distance_pct": round(((close - sma) / sma) * 100.0, 2) if sma else None,
        "is_bull": close >= sma,
    }


def compute_data_health(latest_price_date: date | None, today_ny: date) -> dict:
    """
    Fiyat verisinin tazeliği. Beklenen son bar = bugünden önceki son NYSE işlem günü
    (hafta sonları ve NYSE resmî tatilleri atlanır; 1 işlem günü tolerans sayılır).
    """
    if latest_price_date is None:
        return {"status": "stale", "business_days_behind": None, "message": "Veritabanında hiç fiyat verisi yok."}
    expected = today_ny - timedelta(days=1)
    while not is_trading_day(expected):
        expected -= timedelta(days=1)
    behind = trading_days_between(latest_price_date, expected) if latest_price_date < expected else 0
    if behind <= 1:
        return {"status": "ok", "business_days_behind": behind, "message": None}
    if behind == 2:
        return {"status": "warning", "business_days_behind": behind,
                "message": f"Fiyat verisi {behind} işlem günü geride (son bar {latest_price_date}). Veri akışını kontrol edin."}
    return {"status": "stale", "business_days_behind": behind,
            "message": f"Fiyat verisi {behind} işlem günü eski (son bar {latest_price_date}). Veri kaynağı (yfinance) sorunlu olabilir; sinyallere güvenmeyin."}


def get_status(pipeline_job: dict | None = None, backtest_job: dict | None = None) -> dict:
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT MAX(price_date) FROM market_prices;")
            latest_price_date = cur.fetchone()[0]

            cur.execute(
                "SELECT MAX(signal_date), COUNT(*) FROM signal_history "
                "WHERE signal_date = (SELECT MAX(signal_date) FROM signal_history) "
                "AND symbol IN (SELECT symbol FROM watchlist WHERE is_active);"
            )
            sig_row = cur.fetchone()

            cur.execute("SELECT COUNT(*) FROM watchlist WHERE is_active;")
            active_count = cur.fetchone()[0]

            cur.execute(
                """
                SELECT snapshot_date, effective_capital::float, mtm_equity::float, unrealized_pnl::float,
                       realized_pnl::float, open_positions, peak_equity::float, drawdown_pct::float
                FROM equity_snapshots ORDER BY snapshot_date DESC LIMIT 1;
                """
            )
            eq = cur.fetchone()

            cur.execute(
                "SELECT close_price::float FROM market_prices WHERE symbol = %s ORDER BY price_date DESC LIMIT 200;",
                (BENCHMARK_SYMBOL,),
            )
            closes = [r[0] for r in cur.fetchall()]

    equity = None
    if eq:
        equity = {
            "snapshot_date": _iso(eq[0]),
            "effective_capital": eq[1],
            "mtm_equity": eq[2],
            "unrealized_pnl": eq[3],
            "realized_pnl": eq[4],
            "open_positions": eq[5],
            "peak_equity": eq[6],
            "drawdown_pct": eq[7],
        }

    report_state = load_state("latest_report")
    circuit_breaker = None
    report_updated_at = None
    report_warnings: list = []
    if report_state:
        payload, updated = report_state
        report_updated_at = _iso(updated)
        circuit_breaker = (payload.get("capital") or {}).get("circuit_breaker")
        report_warnings = payload.get("warnings") or []

    return {
        "version": API_VERSION,
        "regime": compute_regime(closes),
        "equity": equity,
        "circuit_breaker": circuit_breaker,
        "data": {
            "latest_price_date": _iso(latest_price_date),
            "latest_signal_date": _iso(sig_row[0]) if sig_row else None,
            "signal_count": sig_row[1] if sig_row else 0,
            "active_watchlist": active_count,
            "report_updated_at": report_updated_at,
            "report_warnings": report_warnings,
        },
        "data_health": compute_data_health(latest_price_date, datetime.now(ZoneInfo("America/New_York")).date()),
        "jobs": {"pipeline": pipeline_job, "backtest": backtest_job},
    }


# ----------------------------------------------------------------------------------------------
# Sinyaller
# ----------------------------------------------------------------------------------------------
_SIGNAL_COLUMNS = (
    "symbol, signal_date, decision, decision_code, confidence_score::float, close_price::float, "
    "stop_loss::float, take_profit::float, finbert_score::float, asset_type, lock_reasons, reasons, risk_plan"
)


def _signal_row_to_dict(r) -> dict:
    return {
        "symbol": r[0],
        "signal_date": _iso(r[1]),
        "decision": r[2],
        "decision_code": r[3],
        "score": r[4],
        "close": r[5],
        "stop_loss": r[6],
        "take_profit": r[7],
        "sentiment": r[8],
        "asset_type": r[9],
        "lock_reasons": r[10] or [],
        "reasons": r[11] or [],
        "risk": r[12],
    }


def latest_signals(decision_code: str | None = None, asset_type: str | None = None, limit: int = 200) -> list[dict]:
    """Aktif izleme listesindeki VE açık portföy pozisyonlarındaki her sembolün en son kayıtlı sinyali."""
    conditions = ["(COALESCE(w.is_active, FALSE) OR p.symbol IS NOT NULL)"]
    params: list = []
    if decision_code:
        conditions.append("t.decision_code = %s")
        params.append(decision_code.strip().upper())
    if asset_type:
        conditions.append("t.asset_type = %s")
        params.append(asset_type.strip().upper())
    params.append(max(1, min(int(limit), 500)))
    query = f"""
        SELECT t.*
        FROM (
            SELECT DISTINCT ON (symbol) {_SIGNAL_COLUMNS}
            FROM signal_history
            ORDER BY symbol, signal_date DESC,
                     CASE WHEN COALESCE(signal_context, 'RADAR') = 'PORTFOLIO' THEN 0 ELSE 1 END,
                     id DESC
        ) t
        LEFT JOIN watchlist w ON w.symbol = t.symbol
        LEFT JOIN portfolio_positions p ON p.symbol = t.symbol
        WHERE {' AND '.join(conditions)}
        ORDER BY t.confidence_score DESC NULLS LAST, t.symbol
        LIMIT %s;
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
    return [_signal_row_to_dict(r) for r in rows]


def signal_history(symbol: str, limit: int = 60) -> list[dict]:
    query = f"""
        SELECT {_SIGNAL_COLUMNS}, outcome_5d_pct::float, outcome_10d_pct::float
        FROM signal_history
        WHERE symbol = %s
        ORDER BY signal_date DESC, id DESC
        LIMIT %s;
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (symbol, max(1, min(int(limit), 500))))
            rows = cur.fetchall()
    out = []
    for r in rows:
        item = _signal_row_to_dict(r[:13])
        item["outcome_5d_pct"] = r[13]
        item["outcome_10d_pct"] = r[14]
        out.append(item)
    return out


def symbol_news(symbol: str, days: int = 14, limit: int = 10) -> list[dict]:
    """Sembolun son haber basliklarini ve FinBERT skorlarini dondurur."""
    query = """
        SELECT title, content, url, finbert_score::float, COALESCE(published_at, created_at) AS pub_ts
        FROM market_news
        WHERE symbol = %s
          AND COALESCE(published_at, created_at) >= NOW() - (%s * INTERVAL '1 day')
        ORDER BY COALESCE(published_at, created_at) DESC
        LIMIT %s;
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (symbol, max(1, min(int(days), 90)), max(1, min(int(limit), 50))))
            rows = cur.fetchall()
    return [
        {
            "title": r[0],
            "summary": (r[1] or "")[:240],
            "url": r[2],
            "score": round(float(r[3]), 3) if r[3] is not None else None,
            "published_at": _iso(r[4]),
        }
        for r in rows
    ]


def symbol_chart_data(symbol: str, days: int = 90) -> dict:
    """Sembol icin fiyat + SMA20/50/200 + RSI serisi, son sinyal gecmisi ve son haberler."""
    fetch_bars = max(220, min(int(days), 365) + 200)
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT price_date,
                       open_price::float AS open,
                       high_price::float AS high,
                       low_price::float AS low,
                       close_price::float AS close,
                       volume::float AS volume
                FROM market_prices
                WHERE symbol = %s
                ORDER BY price_date DESC
                LIMIT %s;
                """,
                (symbol, fetch_bars),
            )
            price_rows = list(reversed(cur.fetchall()))

    series: list[dict] = []
    if price_rows:
        df = pl.DataFrame(
            [(symbol, *r) for r in price_rows],
            schema=["symbol", "price_date", "open", "high", "low", "close", "volume"],
            orient="row",
        )
        ind = add_technical_indicators(df).tail(max(10, min(int(days), 365)))
        for r in ind.iter_rows(named=True):
            series.append({
                "date": _iso(r["price_date"]),
                "open": round(float(r["open"]), 2),
                "high": round(float(r["high"]), 2),
                "low": round(float(r["low"]), 2),
                "close": round(float(r["close"]), 2),
                "volume": int(r["volume"]),
                "sma_20": round(float(r["sma_20"]), 2) if r.get("sma_20") is not None else None,
                "sma_50": round(float(r["sma_50"]), 2) if r.get("sma_50") is not None else None,
                "sma_200": round(float(r["sma_200"]), 2) if r.get("sma_200") is not None else None,
                "rsi_14": round(float(r["rsi_14"]), 1) if r.get("rsi_14") is not None else None,
            })

    hist = signal_history(symbol, limit=15)
    news = symbol_news(symbol, days=14, limit=8)
    return {
        "symbol": symbol,
        "days": len(series),
        "prices": series,
        "latest_signal": hist[0] if hist else None,
        "history": hist,
        "news": news,
    }


def forward_test_stats() -> list[dict]:
    """İleri test: karar koduna göre 5g/10g sonuç ortalaması, QQQ alpha ve TP1/SL isabet oranı."""
    query = """
        SELECT decision_code,
               COUNT(*),
               COUNT(outcome_5d_pct), AVG(outcome_5d_pct)::float, AVG((outcome_5d_pct > 0)::int)::float,
               COUNT(outcome_10d_pct), AVG(outcome_10d_pct)::float, AVG((outcome_10d_pct > 0)::int)::float,
               AVG(outcome_5d_excess_pct)::float, AVG(outcome_10d_excess_pct)::float,
               COUNT(*) FILTER (WHERE outcome_hit = 'TP1'),
               COUNT(*) FILTER (WHERE outcome_hit = 'SL')
        FROM signal_history
        WHERE decision_code IS NOT NULL
          AND COALESCE(signal_context, 'RADAR') = 'RADAR'
        GROUP BY decision_code
        ORDER BY decision_code;
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()
    return [
        {
            "decision_code": r[0],
            "signals": r[1],
            "evaluated_5d": r[2],
            "avg_5d_pct": r[3],
            "hit_rate_5d": r[4],
            "evaluated_10d": r[5],
            "avg_10d_pct": r[6],
            "hit_rate_10d": r[7],
            "avg_5d_excess_pct": r[8] if len(r) > 8 else None,
            "avg_10d_excess_pct": r[9] if len(r) > 9 else None,
            "tp1_hits": r[10] if len(r) > 10 else 0,
            "sl_hits": r[11] if len(r) > 11 else 0,
        }
        for r in rows
    ]


# ----------------------------------------------------------------------------------------------
# Sermaye, portföy, işlemler
# ----------------------------------------------------------------------------------------------
def equity_series(days: int = 365) -> list[dict]:
    query = """
        SELECT snapshot_date, effective_capital::float, mtm_equity::float, unrealized_pnl::float,
               realized_pnl::float, open_positions, peak_equity::float, drawdown_pct::float
        FROM equity_snapshots
        WHERE snapshot_date >= CURRENT_DATE - %s::int
        ORDER BY snapshot_date;
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (max(1, min(int(days), 3650)),))
            rows = cur.fetchall()
    return [
        {
            "date": _iso(r[0]),
            "effective_capital": r[1],
            "mtm_equity": r[2],
            "unrealized_pnl": r[3],
            "realized_pnl": r[4],
            "open_positions": r[5],
            "peak_equity": r[6],
            "drawdown_pct": r[7],
        }
        for r in rows
    ]


def trades_ledger(limit: int = 100) -> dict:
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(realized_pnl), 0)::float,
                       COUNT(*) FILTER (WHERE realized_pnl > 0),
                       COALESCE(AVG(realized_pnl) FILTER (WHERE realized_pnl > 0), 0)::float,
                       COALESCE(AVG(realized_pnl) FILTER (WHERE realized_pnl <= 0), 0)::float
                FROM trades;
                """
            )
            s = cur.fetchone()
            cur.execute(
                """
                SELECT id, symbol, shares::float, entry_price::float, exit_price::float, realized_pnl::float,
                       exit_reason, opened_at, closed_at
                FROM trades ORDER BY closed_at DESC, id DESC LIMIT %s;
                """,
                (max(1, min(int(limit), 1000)),),
            )
            rows = cur.fetchall()
    total = s[0] or 0
    return {
        "summary": {
            "trades": total,
            "total_realized_pnl": s[1],
            "win_rate_pct": round((s[2] / total) * 100.0, 1) if total else None,
            "avg_win": s[3],
            "avg_loss": s[4],
        },
        "trades": [
            {
                "id": r[0], "symbol": r[1], "shares": r[2], "entry_price": r[3], "exit_price": r[4],
                "realized_pnl": r[5], "exit_reason": r[6], "opened_at": _iso(r[7]), "closed_at": _iso(r[8]),
            }
            for r in rows
        ],
    }


def build_portfolio_view(positions: list[dict], latest_close: dict[str, tuple[float, object]], realized_pnl: float, held_advice: dict[str, dict]) -> dict:
    """Saf hesap: pozisyonlara güncel fiyat, PnL ve (varsa) son rapor kararını ekler."""
    items = []
    invested = 0.0
    unrealized = 0.0
    for p in positions:
        cost = p["shares"] * p["entry_price"]
        invested += cost
        close, price_date = latest_close.get(p["symbol"], (None, None))
        item = {**p, "last_close": close, "last_price_date": _iso(price_date)}
        if close is not None:
            value = p["shares"] * close
            pnl = value - cost
            unrealized += pnl
            item.update({
                "market_value": round(value, 2),
                "unrealized_pnl": round(pnl, 2),
                "unrealized_pnl_pct": round((pnl / cost) * 100.0, 2) if cost else None,
                "stop_distance_pct": round(((close - p["stop_loss"]) / close) * 100.0, 2) if p.get("stop_loss") else None,
            })
        advice = held_advice.get(p["symbol"])
        if advice:
            item["advice"] = {
                "decision": advice.get("decision"),
                "decision_code": advice.get("decision_code"),
                "score": advice.get("score"),
                "reasons": advice.get("reasons"),
                "risk": advice.get("risk"),
            }
        items.append(item)
    effective = PORTFOLIO_CAPITAL + realized_pnl
    return {
        "positions": items,
        "capital": {
            "base_capital": PORTFOLIO_CAPITAL,
            "realized_pnl": round(realized_pnl, 2),
            "effective_capital": round(effective, 2),
            "invested_cost": round(invested, 2),
            "available_cash": round(effective - invested, 2),
            "unrealized_pnl": round(unrealized, 2),
            "open_positions": len(items),
            "max_positions": MAX_OPEN_POSITIONS,
        },
    }


def portfolio_view() -> dict:
    from portfolio_cli import list_positions

    positions = list_positions(verbose=False)
    symbols = [p["symbol"] for p in positions]
    latest_close: dict[str, tuple[float, object]] = {}
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COALESCE(SUM(realized_pnl), 0)::float FROM trades;")
            realized = float(cur.fetchone()[0] or 0.0)
            if symbols:
                cur.execute(
                    """
                    SELECT DISTINCT ON (symbol) symbol, close_price::float, price_date
                    FROM market_prices WHERE symbol = ANY(%s)
                    ORDER BY symbol, price_date DESC;
                    """,
                    (symbols,),
                )
                latest_close = {r[0]: (r[1], r[2]) for r in cur.fetchall()}

    held_advice: dict[str, dict] = {}
    report_state = load_state("latest_report")
    if report_state:
        payload, _ = report_state
        held_advice = {item.get("symbol"): item for item in (payload.get("portfolio") or []) if item.get("symbol")}
    return build_portfolio_view(positions, latest_close, realized, held_advice)


def latest_report() -> dict | None:
    state = load_state("latest_report")
    if not state:
        return None
    payload, updated = state
    return {"updated_at": _iso(updated), "report": payload}
