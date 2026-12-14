import sys
from datetime import date, datetime
from zoneinfo import ZoneInfo
import polars as pl
from db import get_db_connection
from logger import get_logger
from config import (
    ASSET_PROFILES,
    BREAKEVEN_BUFFER,
    COMMISSION_RATE,
    PORTFOLIO_CAPITAL,
    MAX_OPEN_POSITIONS,
    MAX_SAME_GROUP_POSITIONS,
    get_all_asset_map,
)
from indicators import add_technical_indicators
from watchlist_cli import add_symbol, validate_symbol

log = get_logger("portfolio_cli")
NY_TZ = ZoneInfo("America/New_York")


class PositionNotFoundError(LookupError):
    """Portföyde istenen sembol için açık pozisyon yok."""


def _get_latest_atr(symbol: str, fallback_price: float) -> float:
    """Canli sinyal motoruyla ayni Wilder RMA (alpha=1/14) ATR hesabini kullanir."""
    query = """
        SELECT price_date,
               open_price::float AS open,
               high_price::float AS high,
               low_price::float AS low,
               close_price::float AS close,
               volume::float AS volume
        FROM market_prices
        WHERE symbol = %s
        ORDER BY price_date DESC
        LIMIT 60;
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (symbol,))
                rows = cur.fetchall()
        if len(rows) >= 15:
            rows = list(reversed(rows))
            df = pl.DataFrame(
                [(symbol, *r) for r in rows],
                schema=["symbol", "price_date", "open", "high", "low", "close", "volume"],
                orient="row",
            )
            ind = add_technical_indicators(df)
            atr = ind["atr_14"].drop_nulls().tail(1)
            if atr.len() > 0 and float(atr[0]) > 0:
                return round(float(atr[0]), 4)
    except Exception as exc:
        log.error(f"{symbol} ATR hesaplanamadı, %2 fallback kullanılıyor: {exc}")
    return round(fallback_price * 0.02, 4)


def list_positions(verbose: bool = True) -> list[dict]:
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT p.symbol, p.shares::float, p.entry_price::float,
                       COALESCE(p.initial_atr::float, 0), COALESCE(p.stop_loss::float, 0),
                       COALESCE(p.tp1::float, 0), COALESCE(p.tp2::float, 0),
                       COALESCE(p.scaled_out, FALSE), p.entry_date,
                       COALESCE(w.asset_type, 'STOCK') AS asset_type
                FROM portfolio_positions p
                LEFT JOIN watchlist w ON p.symbol = w.symbol
                ORDER BY p.symbol;
                """
            )
            rows = cur.fetchall()

    if verbose:
        print("\n--- AÇIK PORTFÖY POZİSYONLARIM (ELİMDEKİ VARLIKLAR) ---")
    result = []
    if not rows:
        if verbose:
            print("  Portföyde şu an açık pozisyon bulunmuyor (Tamamen Nakitte).")
    else:
        for sym, shares, entry_px, i_atr, sl, tp1, tp2, scaled, edate, atype in rows:
            cost = shares * entry_px
            if verbose:
                print(
                    f"  {sym:<8} | {atype:<10} | Adet: {shares:<7.2f} | Maliyet: ${entry_px:<8.2f} | "
                    f"SL: ${sl:<8.2f} | TP1: ${tp1:<8.2f} | TP2: ${tp2:<8.2f} | KısmiSatış: {scaled} | Tarih: {edate}"
                )
            result.append({
                "symbol": sym,
                "asset_type": atype,
                "shares": shares,
                "entry_price": entry_px,
                "initial_atr": i_atr,
                "stop_loss": sl,
                "tp1": tp1,
                "tp2": tp2,
                "scaled_out": scaled,
                "entry_date": str(edate),
                "cost_usd": round(cost, 2),
            })
    if verbose:
        print("-" * 102)
    return result


def buy_position(symbol: str, shares: float, entry_price: float, entry_date_str: str | None = None) -> dict:
    sym = validate_symbol(symbol)
    if shares <= 0 or entry_price <= 0:
        raise ValueError("Adet ve alış fiyatı 0'dan büyük olmalıdır.")

    entry_dt = date.fromisoformat(entry_date_str) if entry_date_str else datetime.now(NY_TZ).date()

    # Sembol zaten watchlist'te varsa manuel/mevcut asset_type ASLA ezilmez
    all_assets = get_all_asset_map()
    if sym not in all_assets:
        add_symbol(sym)
        all_assets = get_all_asset_map()

    atype = all_assets.get(sym, "STOCK")
    profile = ASSET_PROFILES.get(atype, ASSET_PROFILES["STOCK"])
    atr = _get_latest_atr(sym, entry_price)

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COALESCE(SUM(realized_pnl), 0)::float FROM trades;")
            realized = float(cur.fetchone()[0] or 0.0)

            cur.execute("SELECT symbol, shares::float, entry_price::float, COALESCE(stop_loss::float, 0) FROM portfolio_positions;")
            open_rows = {r[0]: (r[1], r[2], r[3]) for r in cur.fetchall()}

            invested = sum(s * p for s, p, _ in open_rows.values())
            avail_cash = (PORTFOLIO_CAPITAL + realized) - invested
            order_cost = shares * entry_price

            if order_cost > avail_cash + 1e-6:
                raise ValueError(f"Yetersiz serbest nakit! Gerekli: ${order_cost:.2f}, Mevcut Nakit: ${avail_cash:.2f}")

            if sym not in open_rows and len(open_rows) >= MAX_OPEN_POSITIONS:
                raise ValueError(f"Maksimum açık pozisyon limitine ({MAX_OPEN_POSITIONS}) ulaşıldı.")

            if sym not in open_rows:
                same_group = sum(1 for p_sym in open_rows if all_assets.get(p_sym, "STOCK") == atype)
                if same_group >= MAX_SAME_GROUP_POSITIONS:
                    raise ValueError(
                        f"{atype} grup limitine ({same_group}/{MAX_SAME_GROUP_POSITIONS}) ulaşıldı."
                    )

            action = "added" if sym in open_rows else "opened"
            if sym in open_rows:
                old_shares, old_px, old_sl = open_rows[sym]
                new_shares = old_shares + shares
                avg_px = ((old_shares * old_px) + (shares * entry_price)) / new_shares
                # Yukselmis trailing stop averaj aliminda asagi cekilmez; yeni maliyetle TP1 yeniden acilir
                new_sl = round(max(old_sl, avg_px - (profile["sl_atr"] * atr)), 4)
                tp1 = round(avg_px + (profile["tp1_atr"] * atr), 4)
                tp2 = round(avg_px + (profile["tp2_atr"] * atr), 4)
                cur.execute(
                    """
                    UPDATE portfolio_positions
                    SET shares = %s, entry_price = %s, initial_atr = %s,
                        stop_loss = %s, tp1 = %s, tp2 = %s,
                        scaled_out = FALSE,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE symbol = %s;
                    """,
                    (new_shares, round(avg_px, 4), atr, new_sl, tp1, tp2, sym),
                )
                result_shares, result_px, result_sl = new_shares, round(avg_px, 4), new_sl
            else:
                sl = round(max(0.01, entry_price - (profile["sl_atr"] * atr)), 4)
                tp1 = round(entry_price + (profile["tp1_atr"] * atr), 4)
                tp2 = round(entry_price + (profile["tp2_atr"] * atr), 4)
                cur.execute(
                    """
                    INSERT INTO portfolio_positions
                        (symbol, shares, entry_price, initial_atr, stop_loss, tp1, tp2, scaled_out, entry_date)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, FALSE, %s);
                    """,
                    (sym, shares, entry_price, atr, sl, tp1, tp2, entry_dt),
                )
                result_shares, result_px, result_sl = shares, entry_price, sl
        conn.commit()
    log.info(f"Portföy güncellendi: {sym} ({atype}) kaydedildi | Tarih: {entry_dt}")
    return {
        "action": action,
        "symbol": sym,
        "asset_type": atype,
        "shares": result_shares,
        "entry_price": result_px,
        "stop_loss": result_sl,
        "tp1": tp1,
        "tp2": tp2,
        "entry_date": str(entry_dt),
    }


def sell_position(
    symbol: str,
    shares: float | None = None,
    exit_price: float | None = None,
    reason: str = "MANUAL_SELL",
    commission_rate: float = COMMISSION_RATE,
) -> dict:
    sym = validate_symbol(symbol)
    if shares is not None and shares <= 0:
        raise ValueError("Satış adedi 0'dan büyük olmalıdır.")
    if exit_price is not None and exit_price <= 0:
        raise ValueError("Satış fiyatı 0'dan büyük olmalıdır.")
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT shares::float, entry_price::float, entry_date FROM portfolio_positions WHERE symbol = %s;",
                (sym,),
            )
            existing = cur.fetchone()
            if not existing:
                raise PositionNotFoundError(f"Portföyde {sym} pozisyonu bulunamadı.")
            old_shares, entry_px, opened_at = existing

            if exit_price is None:
                cur.execute("SELECT close_price::float FROM market_prices WHERE symbol = %s ORDER BY price_date DESC LIMIT 1;", (sym,))
                px_row = cur.fetchone()
                exit_price = px_row[0] if px_row else entry_px

            sold_shares = old_shares if (shares is None or shares >= old_shares) else shares
            gross_pnl = round((exit_price - entry_px) * sold_shares, 4)
            fee_rate = max(0.0, float(commission_rate or 0.0))
            commission = round(((entry_px + exit_price) * sold_shares) * fee_rate, 4)
            realized_pnl = round(gross_pnl - commission, 4)

            cur.execute(
                """
                INSERT INTO trades (symbol, shares, entry_price, exit_price, realized_pnl, exit_reason, opened_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s);
                """,
                (sym, sold_shares, entry_px, exit_price, realized_pnl, reason, opened_at),
            )

            closed_fully = sold_shares >= old_shares
            if closed_fully:
                cur.execute("DELETE FROM portfolio_positions WHERE symbol = %s;", (sym,))
                log.info(f"{sym} pozisyonu kapatıldı | Net Realized PnL: ${realized_pnl:+.2f} (Komisyon: ${commission:.2f})")
            else:
                cur.execute(
                    """
                    UPDATE portfolio_positions
                    SET shares = %s, scaled_out = TRUE, stop_loss = GREATEST(COALESCE(stop_loss, 0), %s),
                        updated_at = CURRENT_TIMESTAMP
                    WHERE symbol = %s;
                    """,
                    (old_shares - sold_shares, round(entry_px * BREAKEVEN_BUFFER, 4), sym),
                )
                log.info(f"{sym} kısmi satış ({sold_shares} adet) | Net Realized PnL: ${realized_pnl:+.2f} | Stop maliyete çekildi")
        conn.commit()
    return {
        "symbol": sym,
        "sold_shares": sold_shares,
        "remaining_shares": 0.0 if closed_fully else round(old_shares - sold_shares, 4),
        "exit_price": exit_price,
        "gross_pnl": gross_pnl,
        "commission": commission,
        "realized_pnl": realized_pnl,
        "closed_fully": closed_fully,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "list":
        list_positions()
    elif sys.argv[1] == "buy" and len(sys.argv) >= 5:
        edate_arg = sys.argv[5] if len(sys.argv) >= 6 else None
        try:
            buy_position(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), edate_arg)
        except ValueError as exc:
            print(f"[HATA] {exc}")
        list_positions()
    elif sys.argv[1] == "sell" and len(sys.argv) >= 3:
        qty = float(sys.argv[3]) if len(sys.argv) >= 4 else None
        px = float(sys.argv[4]) if len(sys.argv) >= 5 else None
        try:
            sell_position(sys.argv[2], qty, px)
        except (PositionNotFoundError, ValueError) as exc:
            print(f"[UYARI] {exc}")
        list_positions()
    else:
        print("Kullanım: python src/portfolio_cli.py [list | buy <SEMBOL> <ADET> <ALIŞ_FİYATI> [YYYY-MM-DD] | sell <SEMBOL> [ADET] [SATIŞ_FİYATI]]")
