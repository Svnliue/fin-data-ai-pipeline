import re
import sys
import yfinance as yf
from db import get_db_connection
from logger import get_logger
from config import ASSET_PROFILES

log = get_logger("watchlist_cli")

SYMBOL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,9}$")

LEVERAGED_KEYWORDS = (
    "2X", "3X", "-2X", "-3X", "ULTRA", "ULTRAPRO",
    "BULL", "BEAR", "SHORT", "INVERSE", "LEVERAGED", "DAILY"
)
COMMODITY_KEYWORDS = (
    "GOLD", "SILVER", "OIL", "CRUDE", "NATURAL GAS",
    "COPPER", "PLATINUM", "COMMODITY", "COMMODITIES", "BULLION", "MINERS"
)


def detect_asset_type(symbol: str) -> tuple[str, str]:
    """
    Yahoo Finance meta verisinden varlik sinifini otomatik tespit eder.
    Donus: (asset_type, tespit_aciklamasi)
    """
    sym = symbol.strip().upper()
    try:
        info = yf.Ticker(sym).info or {}
        quote_type = str(info.get("quoteType", "")).upper()
        name = str(info.get("longName") or info.get("shortName") or "").upper()
        category = str(info.get("category") or "").upper()
        combined = f"{name} {category}"

        if quote_type == "EQUITY":
            return "STOCK", f"Yahoo Finance EQUITY ({info.get('shortName', sym)})"

        if quote_type in ("ETF", "MUTUALFUND", "FUTURE"):
            if any(kw in combined for kw in LEVERAGED_KEYWORDS):
                return "LEVERAGED", f"Kaldıraçlı/Ters ETF ({info.get('shortName', sym)})"
            if quote_type == "FUTURE" or any(kw in combined for kw in COMMODITY_KEYWORDS):
                return "COMMODITY", f"Emtia/Maden Varlığı ({info.get('shortName', sym)})"
            return "SECTOR_ETF", f"Sektör/Endeks ETF ({info.get('shortName', sym)})"

    except Exception as exc:
        log.warning(f"{sym} için Yahoo meta verisi alınamadı, varsayılan STOCK atandı: {exc}")

    return "STOCK", "Varsayılan Profil (STOCK)"


def validate_symbol(symbol: str) -> str:
    """ABD sembolu bicimini dogrular (orn. AAPL, BRK-B, BF.B). Gecersizse ValueError."""
    sym = (symbol or "").strip().upper()
    if not SYMBOL_PATTERN.match(sym):
        raise ValueError(f"Geçersiz sembol: {symbol!r}. Örnek: AAPL, BRK-B")
    return sym


def get_watchlist() -> list[dict]:
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT symbol, asset_type, is_active, added_at::date FROM watchlist ORDER BY is_active DESC, symbol;")
            rows = cur.fetchall()
    return [
        {"symbol": sym, "asset_type": atype, "is_active": bool(active), "added_at": str(added)}
        for sym, atype, active, added in rows
    ]


def list_symbols() -> None:
    rows = get_watchlist()
    print("\n--- KULLANICI İZLEME LİSTESİ (WATCHLIST) ---")
    for item in rows:
        status = "AKTİF" if item["is_active"] else "PASİF"
        print(f"  {item['symbol']:<8} | Tür: {item['asset_type']:<11} | Durum: {status:<6} | Eklenme: {item['added_at']}")
    print("-" * 52)


def _get_existing_type(sym: str) -> str | None:
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT asset_type FROM watchlist WHERE symbol = %s;", (sym,))
            row = cur.fetchone()
    return row[0] if row else None


def add_symbol(symbol: str, asset_type: str | None = None) -> dict:
    """
    - Tür elle verilirse o kullanılır.
    - Sembol zaten listedeyse ve tür verilmediyse MEVCUT TÜR KORUNUR (Yahoo tespiti ezmez).
    - Sembol yeniyse tür Yahoo Finance'ten otomatik tespit edilir.
    """
    sym = validate_symbol(symbol)
    existing_type = _get_existing_type(sym)

    if asset_type:
        resolved_type = asset_type.strip().upper()
        if resolved_type not in ASSET_PROFILES:
            raise ValueError(f"Geçersiz tür: {resolved_type}. Geçerli türler: {', '.join(ASSET_PROFILES)}")
        reason = "Kullanıcı manuel seçimi"
    elif existing_type:
        resolved_type = existing_type
        reason = "Mevcut tür korundu"
    else:
        resolved_type, reason = detect_asset_type(sym)

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO watchlist (symbol, asset_type, is_active)
                VALUES (%s, %s, TRUE)
                ON CONFLICT (symbol) DO UPDATE SET is_active = TRUE, asset_type = EXCLUDED.asset_type;
                """,
                (sym, resolved_type),
            )
        conn.commit()
    log.info(f"Watchlist güncellendi: {sym} -> {resolved_type} ({reason})")
    print(f"[SINIFLANDIRMA] {sym} -> {resolved_type} | Kaynak: {reason}")
    return {"symbol": sym, "asset_type": resolved_type, "reason": reason}


def set_type(symbol: str, asset_type: str) -> dict:
    """Mevcut sembolun turunu degistirir. Sembol listede yoksa LookupError."""
    sym = validate_symbol(symbol)
    resolved_type = asset_type.strip().upper()
    if resolved_type not in ASSET_PROFILES:
        raise ValueError(f"Geçersiz tür: {resolved_type}. Geçerli türler: {', '.join(ASSET_PROFILES)}")
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE watchlist SET asset_type = %s WHERE symbol = %s;", (resolved_type, sym))
            updated = cur.rowcount
        conn.commit()
    if not updated:
        raise LookupError(f"{sym} izleme listesinde bulunamadı. Önce ekleyin: add {sym} {resolved_type}")
    log.info(f"Watchlist türü güncellendi: {sym} -> {resolved_type}")
    return {"symbol": sym, "asset_type": resolved_type}


def remove_symbol(symbol: str) -> dict:
    """Sembolu pasife alir (kayit silinmez). Listede yoksa LookupError."""
    sym = validate_symbol(symbol)
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("UPDATE watchlist SET is_active = FALSE WHERE symbol = %s;", (sym,))
            updated = cur.rowcount
        conn.commit()
    if not updated:
        raise LookupError(f"{sym} izleme listesinde bulunamadı.")
    log.info(f"Watchlist güncellendi: {sym} pasife alındı.")
    return {"symbol": sym, "is_active": False}


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "list":
        list_symbols()
    elif sys.argv[1] == "add" and len(sys.argv) >= 3:
        manual_type = sys.argv[3] if len(sys.argv) >= 4 else None
        try:
            add_symbol(sys.argv[2], manual_type)
        except ValueError as exc:
            print(f"[UYARI] {exc}")
        list_symbols()
    elif sys.argv[1] == "type" and len(sys.argv) >= 4:
        try:
            set_type(sys.argv[2], sys.argv[3])
        except (LookupError, ValueError) as exc:
            print(f"[UYARI] {exc}")
        list_symbols()
    elif sys.argv[1] == "remove" and len(sys.argv) >= 3:
        try:
            remove_symbol(sys.argv[2])
        except (LookupError, ValueError) as exc:
            print(f"[UYARI] {exc}")
        list_symbols()
    else:
        print("Kullanım: python src/watchlist_cli.py [list | add <SEMBOL> [TÜR] | type <SEMBOL> <TÜR> | remove <SEMBOL>]")
        print(f"Geçerli türler: {', '.join(ASSET_PROFILES)}")
