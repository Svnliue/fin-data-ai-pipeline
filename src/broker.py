"""
Broker katmani ve Alpaca Paper Trading (sanal borsa) entegrasyonu.

Varsayilan olarak YALNIZCA paper URL (https://paper-api.alpaca.markets) kabul edilir;
gercek para (live) URL'si acikca ALPACA_ALLOW_LIVE=true verilmedikce reddedilir.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

from config import ASSET_PROFILES, BREAKEVEN_BUFFER, get_all_asset_map
from db import get_db_connection
from logger import get_logger
from portfolio_cli import _get_latest_atr
from watchlist_cli import add_symbol, validate_symbol

log = get_logger("broker")
NY_TZ = ZoneInfo("America/New_York")
DEFAULT_ALPACA_PAPER_URL = "https://paper-api.alpaca.markets"


class BrokerError(RuntimeError):
    """Broker API veya emir yurutme hatasi."""


class BrokerConfigError(BrokerError):
    """Eksik veya guvensiz broker yapilandirmasi."""


def is_alpaca_configured() -> bool:
    mode = os.getenv("BROKER_MODE", "none").strip().lower()
    key = os.getenv("ALPACA_API_KEY", "").strip()
    secret = os.getenv("ALPACA_SECRET_KEY", "").strip()
    return mode == "alpaca" and bool(key) and bool(secret)


def is_auto_trade_enabled() -> bool:
    return (
        is_alpaca_configured()
        and os.getenv("AUTO_TRADE_ENABLED", "false").strip().lower() in ("1", "true", "yes")
    )


def _validate_base_url(base_url: str, allow_live: bool = False) -> str:
    clean = (base_url or DEFAULT_ALPACA_PAPER_URL).strip().rstrip("/")
    if "paper-api" not in clean.lower() and not allow_live:
        raise BrokerConfigError(
            f"Güvenlik koruması: Canlı (gerçek para) Alpaca URL'si engellendi ({clean}). "
            f"Sanal borsa için {DEFAULT_ALPACA_PAPER_URL} kullanın."
        )
    return clean


class AlpacaPaperBroker:
    """Alpaca Trading REST v2 uzerinden Paper Trading istemcisi (ekstra SDK gerektirmez)."""

    name = "alpaca_paper"

    def __init__(
        self,
        api_key: str | None = None,
        secret_key: str | None = None,
        base_url: str | None = None,
        allow_live: bool | None = None,
        timeout: int = 15,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("ALPACA_API_KEY", "")).strip()
        self.secret_key = (secret_key if secret_key is not None else os.getenv("ALPACA_SECRET_KEY", "")).strip()
        if not self.api_key or not self.secret_key:
            raise BrokerConfigError("ALPACA_API_KEY ve ALPACA_SECRET_KEY tanımlı olmalıdır.")
        resolved_allow_live = (
            allow_live
            if allow_live is not None
            else os.getenv("ALPACA_ALLOW_LIVE", "false").strip().lower() in ("1", "true", "yes")
        )
        raw_url = base_url if base_url is not None else os.getenv("ALPACA_BASE_URL", DEFAULT_ALPACA_PAPER_URL)
        self.base_url = _validate_base_url(raw_url, allow_live=resolved_allow_live)
        self.paper = "paper-api" in self.base_url.lower()
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _request(self, method: str, path: str, params: dict | None = None, payload: dict | None = None):
        url = f"{self.base_url}{path}"
        try:
            resp = requests.request(
                method,
                url,
                headers=self._headers(),
                params=params,
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise BrokerError(f"Alpaca bağlantı hatası ({method} {path}): {exc}") from exc

        if resp.status_code == 204:
            return None
        try:
            data = resp.json() if resp.text else {}
        except ValueError:
            data = {"raw": resp.text}

        if resp.status_code >= 400:
            msg = data.get("message") if isinstance(data, dict) else str(data)
            raise BrokerError(f"Alpaca API hatası ({resp.status_code}): {msg or resp.text}")
        return data

    def get_account(self) -> dict:
        raw = self._request("GET", "/v2/account") or {}
        return {
            "broker": self.name,
            "paper": self.paper,
            "status": raw.get("status"),
            "currency": raw.get("currency", "USD"),
            "equity": round(float(raw.get("equity") or 0.0), 2),
            "cash": round(float(raw.get("cash") or 0.0), 2),
            "buying_power": round(float(raw.get("buying_power") or 0.0), 2),
            "portfolio_value": round(float(raw.get("portfolio_value") or raw.get("equity") or 0.0), 2),
            "trading_blocked": bool(raw.get("trading_blocked", False)),
        }

    def list_positions(self) -> list[dict]:
        rows = self._request("GET", "/v2/positions") or []
        out = []
        for p in rows:
            out.append({
                "symbol": str(p.get("symbol", "")).upper(),
                "qty": float(p.get("qty") or 0.0),
                "avg_entry_price": float(p.get("avg_entry_price") or 0.0),
                "current_price": float(p.get("current_price") or 0.0),
                "market_value": round(float(p.get("market_value") or 0.0), 2),
                "unrealized_pl": round(float(p.get("unrealized_pl") or 0.0), 2),
                "unrealized_plpc": round(float(p.get("unrealized_plpc") or 0.0) * 100.0, 2),
            })
        return out

    def list_open_orders(self, symbol: str | None = None) -> list[dict]:
        params = {"status": "open", "nested": "true"}
        if symbol:
            params["symbols"] = validate_symbol(symbol)
        rows = self._request("GET", "/v2/orders", params=params) or []
        return [self._normalize_order(o) for o in rows]

    def list_closed_orders(self, symbol: str | None = None, limit: int = 25) -> list[dict]:
        params: dict = {"status": "closed", "limit": max(1, min(int(limit), 100))}
        if symbol:
            params["symbols"] = validate_symbol(symbol)
        rows = self._request("GET", "/v2/orders", params=params) or []
        return [self._normalize_order(o) for o in rows]

    def _normalize_order(self, raw: dict) -> dict:
        return {
            "id": raw.get("id"),
            "client_order_id": raw.get("client_order_id"),
            "symbol": str(raw.get("symbol", "")).upper(),
            "side": raw.get("side"),
            "type": raw.get("type"),
            "order_class": raw.get("order_class"),
            "time_in_force": raw.get("time_in_force"),
            "qty": float(raw["qty"]) if raw.get("qty") is not None else None,
            "notional": float(raw["notional"]) if raw.get("notional") is not None else None,
            "filled_qty": float(raw["filled_qty"]) if raw.get("filled_qty") is not None else 0.0,
            "filled_avg_price": float(raw["filled_avg_price"]) if raw.get("filled_avg_price") is not None else None,
            "stop_price": float(raw["stop_price"]) if raw.get("stop_price") is not None else None,
            "status": raw.get("status"),
            "submitted_at": raw.get("submitted_at"),
            "filled_at": raw.get("filled_at"),
            "raw": raw,
        }

    def cancel_order(self, order_id: str) -> None:
        self._request("DELETE", f"/v2/orders/{order_id}")

    def cancel_orders_for_symbol(self, symbol: str, side: str | None = None) -> int:
        sym = validate_symbol(symbol)
        cancelled = 0
        for order in self.list_open_orders(symbol=sym):
            if side and order.get("side") != side:
                continue
            if order.get("id"):
                self.cancel_order(order["id"])
                cancelled += 1
        return cancelled

    def submit_buy(
        self,
        symbol: str,
        qty: float | None = None,
        notional: float | None = None,
        stop_loss: float | None = None,
        client_order_id: str | None = None,
    ) -> dict:
        sym = validate_symbol(symbol)
        if notional is None and (qty is None or qty <= 0):
            raise ValueError("Alım emri için qty veya notional > 0 olmalıdır.")
        if notional is not None and notional < 1.0:
            raise ValueError("Notional tutar en az $1 olmalıdır.")

        payload: dict = {
            "symbol": sym,
            "side": "buy",
            "type": "market",
            "time_in_force": "day",
        }
        if client_order_id:
            payload["client_order_id"] = client_order_id[:128]

        is_whole_qty = (
            notional is None
            and qty is not None
            and qty >= 1.0
            and abs(qty - round(qty)) < 1e-6
        )
        if notional is not None:
            payload["notional"] = f"{round(float(notional), 2):.2f}"
        elif is_whole_qty:
            payload["qty"] = str(int(round(qty)))
        else:
            payload["qty"] = f"{round(float(qty), 4)}"

        # Tam adetli alimda Alpaca OTO (One-Triggers-Other) ile aninda GTC saniye-saniye stop-loss bagla
        if is_whole_qty and stop_loss is not None and stop_loss > 0:
            payload["order_class"] = "oto"
            payload["stop_loss"] = {"stop_price": f"{round(float(stop_loss), 2):.2f}"}

        raw = self._request("POST", "/v2/orders", payload=payload)
        order = self._normalize_order(raw or {})
        log.info(f"Alpaca ALIM emri iletildi: {sym} | qty={order['qty']} notional={order['notional']} stop={stop_loss}")
        return order

    def submit_sell(
        self,
        symbol: str,
        qty: float | None = None,
        close_all: bool = False,
        client_order_id: str | None = None,
    ) -> dict:
        sym = validate_symbol(symbol)
        # Acik stop emirleri satisi bloke etmesin diye once iptal edilir
        self.cancel_orders_for_symbol(sym, side="sell")

        if close_all or qty is None:
            raw = self._request("DELETE", f"/v2/positions/{sym}")
            order = self._normalize_order(raw or {})
            log.info(f"Alpaca TAM KAPATMA emri iletildi: {sym}")
            return order

        if qty <= 0:
            raise ValueError("Satış adedi 0'dan büyük olmalıdır.")
        payload: dict = {
            "symbol": sym,
            "side": "sell",
            "type": "market",
            "time_in_force": "day",
            "qty": str(int(round(qty))) if abs(qty - round(qty)) < 1e-6 else f"{round(float(qty), 4)}",
        }
        if client_order_id:
            payload["client_order_id"] = client_order_id[:128]
        raw = self._request("POST", "/v2/orders", payload=payload)
        order = self._normalize_order(raw or {})
        log.info(f"Alpaca KISMİ SATIŞ emri iletildi: {sym} | qty={qty}")
        return order

    def replace_or_set_stop(self, symbol: str, qty: float, stop_price: float, client_order_id: str | None = None) -> dict:
        """
        Acik pozisyon icin Alpaca borsasinda saniye-saniye izlenen GTC Stop-Loss emri kurar/yukseltir.
        Trailing stop kurali geregi stop seviyesi ASLA asagi cekilmez.
        """
        sym = validate_symbol(symbol)
        whole_qty = int(math.floor(float(qty)))
        target_stop = round(float(stop_price), 2)
        if whole_qty < 1 or target_stop <= 0:
            return {
                "symbol": sym,
                "action": "skipped_fractional_stop",
                "reason": "GTC stop emri için en az 1 tam hisse gerekir (küsürat gün sonu motoruyla korunur).",
                "stop_price": target_stop,
            }

        open_stops = [
            o for o in self.list_open_orders(symbol=sym)
            if o.get("side") == "sell" and o.get("type") in ("stop", "stop_limit", "trailing_stop")
        ]
        existing_max = max((float(o.get("stop_price") or 0.0) for o in open_stops), default=0.0)
        if open_stops and existing_max >= target_stop - 0.01:
            return {
                "symbol": sym,
                "action": "unchanged",
                "stop_price": existing_max,
                "order_id": open_stops[0].get("id"),
            }

        for o in open_stops:
            if o.get("id"):
                self.cancel_order(o["id"])

        payload: dict = {
            "symbol": sym,
            "side": "sell",
            "type": "stop",
            "time_in_force": "gtc",
            "qty": str(whole_qty),
            "stop_price": f"{target_stop:.2f}",
        }
        if client_order_id:
            payload["client_order_id"] = client_order_id[:128]
        raw = self._request("POST", "/v2/orders", payload=payload)
        order = self._normalize_order(raw or {})
        order["action"] = "stop_updated" if open_stops else "stop_created"
        log.info(f"Alpaca GTC Stop-Loss güncellendi: {sym} | qty={whole_qty} | stop=${target_stop:.2f}")
        return order


def get_broker() -> AlpacaPaperBroker | None:
    if not is_alpaca_configured():
        return None
    return AlpacaPaperBroker()


def record_broker_order(
    symbol: str,
    side: str,
    status: str,
    order_type: str = "market",
    qty: float | None = None,
    notional: float | None = None,
    stop_price: float | None = None,
    filled_avg_price: float | None = None,
    client_order_id: str | None = None,
    external_order_id: str | None = None,
    reason: str | None = None,
    raw_response: dict | None = None,
    broker_name: str = "alpaca_paper",
) -> None:
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO broker_orders
                        (broker, client_order_id, external_order_id, symbol, side, order_type,
                         qty, notional, stop_price, filled_avg_price, status, reason, raw_response)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (client_order_id) DO UPDATE SET
                        external_order_id = COALESCE(EXCLUDED.external_order_id, broker_orders.external_order_id),
                        filled_avg_price = COALESCE(EXCLUDED.filled_avg_price, broker_orders.filled_avg_price),
                        status = EXCLUDED.status,
                        reason = COALESCE(EXCLUDED.reason, broker_orders.reason),
                        raw_response = COALESCE(EXCLUDED.raw_response, broker_orders.raw_response);
                    """,
                    (
                        broker_name,
                        client_order_id,
                        external_order_id,
                        symbol,
                        side,
                        order_type,
                        qty,
                        notional,
                        stop_price,
                        filled_avg_price,
                        status,
                        (reason or "")[:250] if reason else None,
                        json.dumps(raw_response, ensure_ascii=False, default=str) if raw_response is not None else None,
                    ),
                )
            conn.commit()
    except Exception as exc:
        log.warning(f"Broker emri DB'ye kaydedilemedi ({symbol}): {exc}")


def list_recent_broker_orders(limit: int = 30) -> list[dict]:
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, broker, client_order_id, external_order_id, symbol, side, order_type,
                           qty::float, notional::float, stop_price::float, filled_avg_price::float,
                           status, reason, created_at
                    FROM broker_orders
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s;
                    """,
                    (max(1, min(int(limit), 200)),),
                )
                rows = cur.fetchall()
        return [
            {
                "id": r[0],
                "broker": r[1],
                "client_order_id": r[2],
                "external_order_id": r[3],
                "symbol": r[4],
                "side": r[5],
                "order_type": r[6],
                "qty": r[7],
                "notional": r[8],
                "stop_price": r[9],
                "filled_avg_price": r[10],
                "status": r[11],
                "reason": r[12],
                "created_at": r[13].isoformat() if r[13] else None,
            }
            for r in rows
        ]
    except Exception as exc:
        log.warning(f"broker_orders okunamadi: {exc}")
        return []


def sync_broker_to_db(broker: AlpacaPaperBroker) -> dict:
    """
    Alpaca Paper uzerindeki gercek acik pozisyonlari ve gun ici stop-loss ile kapanmis islemleri
    yerel portfolio_positions ve trades tablolarina esitler.
    """
    remote_positions = {p["symbol"]: p for p in broker.list_positions() if p["qty"] > 0}
    all_assets = get_all_asset_map()
    today_ny = datetime.now(NY_TZ).date()

    added_local: list[str] = []
    updated_local: list[str] = []
    closed_detected: list[dict] = []

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT symbol, shares::float, entry_price::float,
                       COALESCE(stop_loss::float, 0), entry_date
                FROM portfolio_positions;
                """
            )
            local_rows = {
                r[0]: {"shares": r[1], "entry_price": r[2], "stop_loss": r[3], "entry_date": r[4]}
                for r in cur.fetchall()
            }

            # 1. Yerelde acik gorunen ama Alpaca'da artik olmayan pozisyonlar (orn. gun ici stop-loss vuruldu!)
            for sym, local_pos in local_rows.items():
                if sym in remote_positions:
                    continue
                closed_orders = []
                try:
                    closed_orders = [
                        o for o in broker.list_closed_orders(symbol=sym, limit=10)
                        if o.get("side") == "sell" and o.get("status") == "filled" and o.get("filled_avg_price")
                    ]
                except Exception as exc:
                    log.warning(f"Alpaca kapali emir kontrolu basarisiz ({sym}): {exc}")

                if closed_orders:
                    exit_px = float(closed_orders[0]["filled_avg_price"])
                    exit_reason = f"ALPACA_{str(closed_orders[0].get('type') or 'EXIT').upper()}"
                else:
                    exit_px = local_pos["stop_loss"] if local_pos["stop_loss"] > 0 else local_pos["entry_price"]
                    exit_reason = "ALPACA_SYNC_CLOSED"

                pnl = round((exit_px - local_pos["entry_price"]) * local_pos["shares"], 4)
                cur.execute(
                    """
                    INSERT INTO trades (symbol, shares, entry_price, exit_price, realized_pnl, exit_reason, opened_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s);
                    """,
                    (sym, local_pos["shares"], local_pos["entry_price"], exit_px, pnl, exit_reason, local_pos["entry_date"]),
                )
                cur.execute("DELETE FROM portfolio_positions WHERE symbol = %s;", (sym,))
                closed_detected.append({"symbol": sym, "exit_price": exit_px, "realized_pnl": pnl, "reason": exit_reason})
                log.info(f"Alpaca senkronizasyon: {sym} kapanmış (Fiyat ${exit_px:.2f}, PnL ${pnl:+.2f}, {exit_reason})")

            # 2. Alpaca'da acik olan pozisyonlari yerele yaz / guncelle
            for sym, rpos in remote_positions.items():
                if sym not in all_assets:
                    try:
                        add_symbol(sym)
                        all_assets = get_all_asset_map()
                    except Exception:
                        pass
                atype = all_assets.get(sym, "STOCK")
                profile = ASSET_PROFILES.get(atype, ASSET_PROFILES["STOCK"])
                qty = round(rpos["qty"], 4)
                avg_px = round(rpos["avg_entry_price"], 4)

                if sym not in local_rows:
                    atr = _get_latest_atr(sym, avg_px)
                    sl = round(max(0.01, avg_px - (profile["sl_atr"] * atr)), 4)
                    tp1 = round(avg_px + (profile["tp1_atr"] * atr), 4)
                    tp2 = round(avg_px + (profile["tp2_atr"] * atr), 4)
                    cur.execute(
                        """
                        INSERT INTO portfolio_positions
                            (symbol, shares, entry_price, initial_atr, stop_loss, tp1, tp2, scaled_out, entry_date)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, FALSE, %s);
                        """,
                        (sym, qty, avg_px, atr, sl, tp1, tp2, today_ny),
                    )
                    added_local.append(sym)
                else:
                    old_qty = local_rows[sym]["shares"]
                    old_px = local_rows[sym]["entry_price"]
                    scaled_partial = qty < old_qty - 1e-4
                    if abs(qty - old_qty) > 1e-4 or abs(avg_px - old_px) > 1e-3:
                        cur.execute(
                            """
                            UPDATE portfolio_positions
                            SET shares = %s,
                                entry_price = %s,
                                scaled_out = CASE WHEN %s THEN TRUE ELSE scaled_out END,
                                stop_loss = CASE WHEN %s THEN GREATEST(COALESCE(stop_loss, 0), %s) ELSE stop_loss END,
                                updated_at = CURRENT_TIMESTAMP
                            WHERE symbol = %s;
                            """,
                            (qty, avg_px, scaled_partial, scaled_partial, round(avg_px * BREAKEVEN_BUFFER, 4), sym),
                        )
                        updated_local.append(sym)
        conn.commit()

    return {
        "synced_open": len(remote_positions),
        "added_local": added_local,
        "updated_local": updated_local,
        "closed_detected": closed_detected,
    }


def _already_submitted(client_order_id: str) -> bool:
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM broker_orders WHERE client_order_id = %s AND status NOT IN ('failed', 'rejected');",
                    (client_order_id,),
                )
                return cur.fetchone() is not None
    except Exception:
        return False


def execute_report_orders(report: dict, broker: AlpacaPaperBroker) -> dict:
    """
    signal_engine raporundaki EXIT, PARTIAL_EXIT, HOLD (trailing stop yukseltme) ve BUY/STRONG_BUY
    kararlarini Alpaca Paper uzerinde idempotent (cift emir korumali) olarak uygular.
    """
    executed: list[dict] = []
    skipped: list[dict] = []
    errors: list[dict] = []

    # 1. Acik pozisyonlar: once cikislar ve stop guncellemeleri
    for item in report.get("portfolio") or []:
        sym = item["symbol"]
        code = item.get("decision_code")
        risk = item.get("risk") or {}
        bar_date = str(risk.get("bar_date") or datetime.now(NY_TZ).date())
        shares = float(risk.get("shares") or 0.0)
        stop_loss = risk.get("stop_loss")

        if code == "EXIT":
            cid = f"alpha-exit-{sym}-{bar_date}"
            if _already_submitted(cid):
                skipped.append({"symbol": sym, "action": "EXIT", "reason": "already_submitted"})
                continue
            try:
                order = broker.submit_sell(sym, close_all=True, client_order_id=cid)
                record_broker_order(
                    sym, "sell", order.get("status") or "submitted",
                    order_type="market", qty=shares, client_order_id=cid,
                    external_order_id=order.get("id"), reason=item.get("decision"), raw_response=order.get("raw"),
                )
                executed.append({"symbol": sym, "action": "EXIT", "order_id": order.get("id"), "status": order.get("status")})
            except Exception as exc:
                record_broker_order(sym, "sell", "failed", qty=shares, client_order_id=cid, reason=str(exc))
                errors.append({"symbol": sym, "action": "EXIT", "error": str(exc)})

        elif code == "PARTIAL_EXIT" and shares > 0:
            cid = f"alpha-partial-{sym}-{bar_date}"
            if _already_submitted(cid):
                skipped.append({"symbol": sym, "action": "PARTIAL_EXIT", "reason": "already_submitted"})
                continue
            sell_qty = round(shares * 0.5, 4)
            try:
                order = broker.submit_sell(sym, qty=sell_qty, close_all=False, client_order_id=cid)
                record_broker_order(
                    sym, "sell", order.get("status") or "submitted",
                    order_type="market", qty=sell_qty, client_order_id=cid,
                    external_order_id=order.get("id"), reason=item.get("decision"), raw_response=order.get("raw"),
                )
                executed.append({"symbol": sym, "action": "PARTIAL_EXIT", "qty": sell_qty, "order_id": order.get("id")})
                # Kalan tam adet icin breakeven stop-loss kur
                rem_qty = shares - sell_qty
                be_stop = risk.get("breakeven_stop") or stop_loss
                if rem_qty >= 1.0 and be_stop:
                    try:
                        broker.replace_or_set_stop(sym, rem_qty, float(be_stop), client_order_id=f"alpha-bestop-{sym}-{bar_date}")
                    except Exception as stop_exc:
                        log.warning(f"Kismi satis sonrasi breakeven stop kurulamadi ({sym}): {stop_exc}")
            except Exception as exc:
                record_broker_order(sym, "sell", "failed", qty=sell_qty, client_order_id=cid, reason=str(exc))
                errors.append({"symbol": sym, "action": "PARTIAL_EXIT", "error": str(exc)})

        elif code == "HOLD" and shares >= 1.0 and stop_loss:
            try:
                res = broker.replace_or_set_stop(sym, shares, float(stop_loss))
                if res.get("action") in ("stop_created", "stop_updated"):
                    record_broker_order(
                        sym, "sell", res.get("status") or "submitted",
                        order_type="stop", qty=int(math.floor(shares)), stop_price=float(stop_loss),
                        external_order_id=res.get("id"), reason="Trailing Stop Güncellemesi", raw_response=res.get("raw"),
                    )
                    executed.append({"symbol": sym, "action": res["action"], "stop_price": float(stop_loss)})
            except Exception as exc:
                errors.append({"symbol": sym, "action": "TRAILING_STOP", "error": str(exc)})

    # 2. Yeni giris sinyalleri (AL / GUCLU AL)
    for item in report.get("radar") or []:
        if item.get("decision_code") not in ("BUY", "STRONG_BUY"):
            continue
        sym = item["symbol"]
        risk = item.get("risk") or {}
        bar_date = str(risk.get("bar_date") or datetime.now(NY_TZ).date())
        shares = float(risk.get("shares") or 0.0)
        pos_usd = float(risk.get("position_usd") or 0.0)
        stop_loss = risk.get("stop_loss")
        if shares <= 0 or pos_usd < 1.0:
            continue

        cid = f"alpha-buy-{sym}-{bar_date}"
        if _already_submitted(cid):
            skipped.append({"symbol": sym, "action": "BUY", "reason": "already_submitted"})
            continue

        # >= 1 tam hisse aliniyorsa tam adet kullan ki Alpaca OTO ile aninda saniye-saniye GTC stop baglansin
        whole_shares = int(math.floor(shares))
        try:
            if whole_shares >= 1:
                order = broker.submit_buy(sym, qty=float(whole_shares), stop_loss=stop_loss, client_order_id=cid)
            else:
                order = broker.submit_buy(sym, notional=pos_usd, stop_loss=None, client_order_id=cid)
            record_broker_order(
                sym, "buy", order.get("status") or "submitted",
                order_type="oto_market" if (whole_shares >= 1 and stop_loss) else "market",
                qty=float(whole_shares) if whole_shares >= 1 else shares,
                notional=None if whole_shares >= 1 else pos_usd,
                stop_price=float(stop_loss) if (whole_shares >= 1 and stop_loss) else None,
                client_order_id=cid,
                external_order_id=order.get("id"),
                reason=item.get("decision"),
                raw_response=order.get("raw"),
            )
            executed.append({
                "symbol": sym,
                "action": "BUY",
                "qty": whole_shares if whole_shares >= 1 else shares,
                "stop_loss": stop_loss if whole_shares >= 1 else None,
                "order_id": order.get("id"),
            })
        except Exception as exc:
            record_broker_order(sym, "buy", "failed", qty=shares, stop_price=stop_loss, client_order_id=cid, reason=str(exc))
            errors.append({"symbol": sym, "action": "BUY", "error": str(exc)})

    return {"executed": executed, "skipped": skipped, "errors": errors}
