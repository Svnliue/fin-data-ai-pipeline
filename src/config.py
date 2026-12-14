import os
from dotenv import load_dotenv
from logger import get_logger

load_dotenv()
log = get_logger("config")

DEFAULT_ASSET_MAP = {
    "AAPL": "STOCK",
    "NVDA": "STOCK",
    "MSFT": "STOCK",
    "JPM": "STOCK",
    "LLY": "STOCK",
    "COST": "STOCK",
    "CAT": "STOCK",
    "GLD": "COMMODITY",
    "SLV": "COMMODITY",
    "XLE": "SECTOR_ETF",
    "XLF": "SECTOR_ETF",
    "XLV": "SECTOR_ETF",
    "XLI": "SECTOR_ETF",
    "XLP": "SECTOR_ETF",
    "IEF": "SECTOR_ETF",
    "IREX": "LEVERAGED",
}
DEFAULT_SYMBOLS = list(DEFAULT_ASSET_MAP.keys())
BENCHMARK_SYMBOL = "QQQ"
PRICE_PERIOD = "5y"

PORTFOLIO_CAPITAL = float(os.getenv("PORTFOLIO_CAPITAL", "10000.0"))
RISK_PER_TRADE = float(os.getenv("RISK_PER_TRADE", "0.01"))
MAX_POSITION_PCT = float(os.getenv("MAX_POSITION_PCT", "0.25"))
MAX_OPEN_POSITIONS = int(os.getenv("MAX_OPEN_POSITIONS", "3"))
MAX_SAME_GROUP_POSITIONS = int(os.getenv("MAX_SAME_GROUP_POSITIONS", "2"))
MAX_DRAWDOWN_PCT = float(os.getenv("MAX_DRAWDOWN_PCT", "0.12"))
MAX_DAILY_LOSS_PCT = float(os.getenv("MAX_DAILY_LOSS_PCT", "0.03"))
COMMISSION_RATE = float(os.getenv("COMMISSION_RATE", "0.001"))
SLIPPAGE_RATE = float(os.getenv("SLIPPAGE_RATE", "0.0005"))
BREAKEVEN_BUFFER = float(os.getenv("BREAKEVEN_BUFFER", "1.002"))
STALE_DATA_MAX_DAYS = int(os.getenv("STALE_DATA_MAX_DAYS", "5"))
FINBERT_HALF_LIFE_DAYS = float(os.getenv("FINBERT_HALF_LIFE_DAYS", "2.0"))
ADX_MIN_TREND = float(os.getenv("ADX_MIN_TREND", "20.0"))
NEWS_MIN_HEADLINES = int(os.getenv("NEWS_MIN_HEADLINES", "3"))  # bundan az haberle duyarlılık nötr (0) sayılır
MAX_ATR_PCT = float(os.getenv("MAX_ATR_PCT", "15.0"))  # ATR/fiyat bu yüzdeyi aşarsa yeni giriş sinyali verilmez (aşırı oynak)
STRONG_VOL_RATIO = float(os.getenv("STRONG_VOL_RATIO", "1.5"))
BUY_SCORE_THRESHOLD = float(os.getenv("BUY_SCORE_THRESHOLD", "1.5"))
STRONG_BUY_SCORE_THRESHOLD = float(os.getenv("STRONG_BUY_SCORE_THRESHOLD", "2.25"))
CB_PEAK_LOOKBACK_DAYS = int(os.getenv("CB_PEAK_LOOKBACK_DAYS", "60"))
# Hipotez bayragi: True ise TP-1 sonrasi kalan yarim pozisyon TP-2 ile kapatilmaz, sadece trailing stop ile tasinir.
RUNNER_AFTER_TP1 = os.getenv("RUNNER_AFTER_TP1", "false").strip().lower() in ("1", "true", "yes")
ALLOW_FRACTIONAL_SHARES = os.getenv("ALLOW_FRACTIONAL_SHARES", "true").strip().lower() in ("1", "true", "yes")
MAX_EXTENSION_ATR = float(os.getenv("MAX_EXTENSION_ATR", "3.0"))  # Fiyat SMA20'den bu kadar ATR yukaridacsa asiri uzama kilidi
MACRO_HYSTERESIS_PCT = float(os.getenv("MACRO_HYSTERESIS_PCT", "0.01"))  # QQQ SMA200 histerezis bandi (%1)
FINBERT_SCORE_WEIGHT = float(os.getenv("FINBERT_SCORE_WEIGHT", "0.75"))  # FinBERT teyit agirligi (teknik trendi tek basina ezmez)
INCLUDE_BENCHMARK_NEWS = os.getenv("INCLUDE_BENCHMARK_NEWS", "true").strip().lower() in ("1", "true", "yes")
SCHEDULE_TIME = os.getenv("SCHEDULE_TIME", "16:30")

# Broker / Paper Trading (Alpaca Paper API varsayilan olarak guvenli paper URL kullanir)
BROKER_MODE = os.getenv("BROKER_MODE", "none").strip().lower()  # none | alpaca
AUTO_TRADE_ENABLED = os.getenv("AUTO_TRADE_ENABLED", "false").strip().lower() in ("1", "true", "yes")
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "").strip()
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "").strip()
ALPACA_BASE_URL = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets").strip().rstrip("/")
ALPACA_ALLOW_LIVE = os.getenv("ALPACA_ALLOW_LIVE", "false").strip().lower() in ("1", "true", "yes")

ASSET_PROFILES = {
    "STOCK": {
        "require_macro_bull": True,
        "require_stock_sma200": True,
        "sl_atr": 3.0,
        "tp1_atr": 2.0,
        "tp2_atr": 5.0,
        "max_hold_days": None,
    },
    "COMMODITY": {
        "require_macro_bull": False,
        "require_stock_sma200": True,
        "sl_atr": 3.0,
        "tp1_atr": 2.0,
        "tp2_atr": 5.0,
        "max_hold_days": None,
    },
    "SECTOR_ETF": {
        "require_macro_bull": False,
        "require_stock_sma200": True,
        "sl_atr": 3.0,
        "tp1_atr": 2.0,
        "tp2_atr": 5.0,
        "max_hold_days": None,
    },
    "LEVERAGED": {
        "require_macro_bull": False,
        "require_stock_sma200": False,
        "sl_atr": 1.5,
        "tp1_atr": 1.5,
        "tp2_atr": 2.5,
        "max_hold_days": 15,
    },
}
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FINBERT_MODEL = "ProsusAI/finbert"


def get_all_asset_map() -> dict[str, str]:
    try:
        from db import get_db_connection
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT symbol, asset_type FROM watchlist ORDER BY symbol;")
                rows = dict(cur.fetchall())
                return rows if rows else DEFAULT_ASSET_MAP
    except Exception as exc:
        log.error(f"Watchlist tam tablosu okunamadi: {exc}")
        return DEFAULT_ASSET_MAP


def get_active_asset_map() -> dict[str, str]:
    try:
        from db import get_db_connection
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT symbol, asset_type FROM watchlist WHERE is_active = TRUE ORDER BY symbol;")
                rows = dict(cur.fetchall())
                return rows if rows else DEFAULT_ASSET_MAP
    except Exception as exc:
        log.error(f"Aktif watchlist okunamadi, varsayilan listeye dusuldu: {exc}")
        return DEFAULT_ASSET_MAP


def get_active_symbols() -> list[str]:
    return list(get_active_asset_map().keys())


SYMBOLS = DEFAULT_SYMBOLS
