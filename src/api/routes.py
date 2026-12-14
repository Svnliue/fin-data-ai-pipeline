from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

import broker as broker_mod
import portfolio_cli
import watchlist_cli
from api import services
from api.jobs import JobAlreadyRunningError, jobs
from api.schemas import (
    BrokerOrderRequest,
    BuyRequest,
    PipelineRunRequest,
    RagRequest,
    SellRequest,
    WatchlistAddRequest,
    WatchlistTypeRequest,
)
from api.security import require_api_key
from app_state import load_state, save_state

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])


def _unprocessable(exc: Exception) -> HTTPException:
    return HTTPException(status_code=422, detail=str(exc))


def _not_found(exc: Exception) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


# ------------------------------- Durum ve raporlar -------------------------------
@router.get("/status")
def status() -> dict:
    return services.get_status(jobs.get("pipeline"), jobs.get("backtest"))


@router.get("/report/latest")
def report_latest() -> dict:
    data = services.latest_report()
    if data is None:
        raise HTTPException(status_code=404, detail="Henüz rapor yok. POST /api/v1/pipeline/run ile üretin.")
    return data


# ------------------------------- Sinyaller -------------------------------
@router.get("/signals/latest")
def signals_latest(
    decision_code: Annotated[
        str | None,
        Query(description="Örn. STRONG_BUY, BUY, LOCKED, NEUTRAL, HOLD, PARTIAL_EXIT, EXIT"),
    ] = None,
    asset_type: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> dict:
    items = services.latest_signals(decision_code, asset_type, limit)
    return {"count": len(items), "signals": items}


@router.get("/signals/{symbol}/history")
def signals_history(symbol: str, limit: Annotated[int, Query(ge=1, le=500)] = 60) -> dict:
    try:
        sym = watchlist_cli.validate_symbol(symbol)
    except ValueError as exc:
        raise _unprocessable(exc)
    return {"symbol": sym, "history": services.signal_history(sym, limit)}


@router.get("/symbols/{symbol}/chart")
def symbol_chart(symbol: str, days: Annotated[int, Query(ge=10, le=365)] = 90) -> dict:
    try:
        sym = watchlist_cli.validate_symbol(symbol)
    except ValueError as exc:
        raise _unprocessable(exc)
    return services.symbol_chart_data(sym, days)


@router.get("/news/{symbol}")
def symbol_news(
    symbol: str,
    days: Annotated[int, Query(ge=1, le=90)] = 14,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> dict:
    try:
        sym = watchlist_cli.validate_symbol(symbol)
    except ValueError as exc:
        raise _unprocessable(exc)
    items = services.symbol_news(sym, days, limit)
    return {"symbol": sym, "count": len(items), "news": items}


@router.get("/forward-test")
def forward_test() -> dict:
    return {"by_decision_code": services.forward_test_stats()}


# ------------------------------- Sermaye, portföy, işlemler -------------------------------
@router.get("/equity")
def equity(days: Annotated[int, Query(ge=1, le=3650)] = 365) -> dict:
    return {"days": days, "series": services.equity_series(days)}


@router.get("/trades")
def trades(limit: Annotated[int, Query(ge=1, le=1000)] = 100) -> dict:
    return services.trades_ledger(limit)


@router.get("/portfolio")
def portfolio() -> dict:
    return services.portfolio_view()


@router.post("/portfolio/positions", status_code=201)
def portfolio_buy(body: BuyRequest, symbol: Annotated[str, Query(min_length=1, max_length=10)]) -> dict:
    try:
        return portfolio_cli.buy_position(symbol, body.shares, body.entry_price, body.entry_date.isoformat() if body.entry_date else None)
    except ValueError as exc:
        raise _unprocessable(exc)


@router.post("/portfolio/positions/{symbol}/sell")
def portfolio_sell(symbol: str, body: SellRequest) -> dict:
    try:
        return portfolio_cli.sell_position(symbol, body.shares, body.exit_price)
    except portfolio_cli.PositionNotFoundError as exc:
        raise _not_found(exc)
    except ValueError as exc:
        raise _unprocessable(exc)


# ------------------------------- İzleme listesi -------------------------------
@router.get("/watchlist")
def watchlist_list() -> dict:
    return {"watchlist": watchlist_cli.get_watchlist()}


@router.post("/watchlist", status_code=201)
def watchlist_add(body: WatchlistAddRequest) -> dict:
    try:
        return watchlist_cli.add_symbol(body.symbol, body.asset_type)
    except ValueError as exc:
        raise _unprocessable(exc)


@router.patch("/watchlist/{symbol}")
def watchlist_set_type(symbol: str, body: WatchlistTypeRequest) -> dict:
    try:
        return watchlist_cli.set_type(symbol, body.asset_type)
    except LookupError as exc:
        raise _not_found(exc)
    except ValueError as exc:
        raise _unprocessable(exc)


@router.delete("/watchlist/{symbol}")
def watchlist_remove(symbol: str) -> dict:
    try:
        return watchlist_cli.remove_symbol(symbol)
    except LookupError as exc:
        raise _not_found(exc)
    except ValueError as exc:
        raise _unprocessable(exc)


# ------------------------------- RAG -------------------------------
@router.post("/rag/query")
def rag_query(body: RagRequest) -> dict:
    from rag_query import query_financial_rag

    symbol = None
    if body.symbol:
        try:
            symbol = watchlist_cli.validate_symbol(body.symbol)
        except ValueError as exc:
            raise _unprocessable(exc)
    return query_financial_rag(body.question, symbol, body.top_k)


# ------------------------------- Boru hattı ve backtest işleri -------------------------------
def _pipeline_job(skip_fetch: bool, notify: bool) -> dict:
    from pipeline_runner import run_full_pipeline

    result = run_full_pipeline(skip_fetch=skip_fetch, notify=notify)
    report = result["report"]
    return {
        "elapsed_seconds": result["elapsed_seconds"],
        "radar_count": len(report.get("radar", [])),
        "portfolio_count": len(report.get("portfolio", [])),
        "warnings": report.get("warnings", []),
    }


def _backtest_job() -> dict:
    import backtest

    results, summary = backtest.run_backtest()
    save_state("backtest_summary", {"symbols": results, "portfolio": summary})
    return {
        "symbols": len(results),
        "total_trades": summary.get("total_trades"),
        "total_return_pct": summary.get("total_return_pct"),
    }


@router.post("/pipeline/run", status_code=202)
def pipeline_run(body: PipelineRunRequest | None = None) -> dict:
    opts = body or PipelineRunRequest()
    try:
        return jobs.start("pipeline", _pipeline_job, opts.skip_fetch, opts.notify)
    except JobAlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/pipeline/status")
def pipeline_status() -> dict:
    return {"job": jobs.get("pipeline")}


@router.post("/backtest/run", status_code=202)
def backtest_run() -> dict:
    try:
        return jobs.start("backtest", _backtest_job)
    except JobAlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get("/backtest/summary")
def backtest_summary() -> dict:
    state = load_state("backtest_summary")
    if not state:
        raise HTTPException(status_code=404, detail="Henüz backtest özeti yok. POST /api/v1/backtest/run ile üretin.")
    payload, updated = state
    return {"updated_at": services._iso(updated), "job": jobs.get("backtest"), "data": payload}


# ------------------------------- Sanal Borsa (Alpaca Paper) -------------------------------
@router.get("/broker/status")
def broker_status() -> dict:
    configured = broker_mod.is_alpaca_configured()
    auto_enabled = broker_mod.is_auto_trade_enabled()
    if not configured:
        return {
            "configured": False,
            "mode": "none",
            "auto_trade_enabled": False,
            "paper": True,
            "account": None,
            "positions": [],
            "open_orders": [],
            "error": None,
        }
    try:
        brk = broker_mod.get_broker()
        assert brk is not None
        account = brk.get_account()
        positions = brk.list_positions()
        open_orders = [
            {k: v for k, v in o.items() if k != "raw"}
            for o in brk.list_open_orders()
        ]
        return {
            "configured": True,
            "mode": "alpaca",
            "auto_trade_enabled": auto_enabled,
            "paper": brk.paper,
            "account": account,
            "positions": positions,
            "open_orders": open_orders,
            "error": None,
        }
    except Exception as exc:
        return {
            "configured": True,
            "mode": "alpaca",
            "auto_trade_enabled": auto_enabled,
            "paper": True,
            "account": None,
            "positions": [],
            "open_orders": [],
            "error": str(exc),
        }


@router.get("/broker/orders")
def broker_orders(limit: Annotated[int, Query(ge=1, le=200)] = 30) -> dict:
    return {"orders": broker_mod.list_recent_broker_orders(limit)}


@router.post("/broker/sync")
def broker_sync() -> dict:
    brk = broker_mod.get_broker()
    if brk is None:
        raise HTTPException(status_code=400, detail="Alpaca Paper yapılandırılmamış (.env: BROKER_MODE=alpaca, ALPACA_API_KEY, ALPACA_SECRET_KEY).")
    try:
        return broker_mod.sync_broker_to_db(brk)
    except broker_mod.BrokerError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@router.post("/broker/order", status_code=201)
def broker_submit_order(body: BrokerOrderRequest) -> dict:
    brk = broker_mod.get_broker()
    if brk is None:
        raise HTTPException(status_code=400, detail="Alpaca Paper yapılandırılmamış.")
    try:
        sym = watchlist_cli.validate_symbol(body.symbol)
        if body.side == "buy":
            if body.qty is None and body.notional is None:
                raise ValueError("Alım için adet (qty) veya dolar tutarı (notional) girin.")
            order = brk.submit_buy(sym, qty=body.qty, notional=body.notional, stop_loss=body.stop_loss)
            broker_mod.record_broker_order(
                sym, "buy", order.get("status") or "submitted",
                order_type=order.get("type") or "market",
                qty=order.get("qty"), notional=order.get("notional"),
                stop_price=body.stop_loss, external_order_id=order.get("id"),
                reason="PANEL_MANUAL_ORDER", raw_response=order.get("raw"),
            )
        else:
            order = brk.submit_sell(sym, qty=body.qty, close_all=body.close_all or body.qty is None)
            broker_mod.record_broker_order(
                sym, "sell", order.get("status") or "submitted",
                order_type=order.get("type") or "market",
                qty=order.get("qty"), external_order_id=order.get("id"),
                reason="PANEL_MANUAL_ORDER", raw_response=order.get("raw"),
            )
        return {k: v for k, v in order.items() if k != "raw"}
    except ValueError as exc:
        raise _unprocessable(exc)
    except broker_mod.BrokerError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
