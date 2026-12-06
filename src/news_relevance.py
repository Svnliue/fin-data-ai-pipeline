"""
Haber alaka filtresi.

yfinance, bir sembole bağlı haberlerin içine alakasız hikayeler de koyuyor (örn. AAPL altında Tesla/Bitcoin haberi).
Bu modül tekil hisseler (STOCK) için başlık+özette sembolün ya da şirket adının geçmesini şart koşar.
ETF / emtia / kaldıraçlı ürünlerde sektör haberi zaten doğal olarak ilgilidir; onlara filtre uygulanmaz.
"""
import re

_COMPANY_SUFFIXES = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|holdings?|group|class [a-c]|the)\b\.?",
    re.IGNORECASE,
)
FILTERED_ASSET_TYPES = {"STOCK"}


def alias_from_name(name: str | None) -> str | None:
    """'Apple Inc.' -> 'Apple'. Çok kısa (<3 harf) sonuçlar belirsiz olduğu için atılır."""
    if not name:
        return None
    cleaned = _COMPANY_SUFFIXES.sub(" ", name)
    cleaned = re.sub(r"[^\w&\- ]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if len(cleaned) >= 3 else None


def is_relevant(symbol: str, asset_type: str, title: str, summary: str = "", aliases: list[str] | None = None) -> bool:
    if asset_type not in FILTERED_ASSET_TYPES:
        return True
    text = f"{title or ''} {summary or ''}"
    sym = re.escape(symbol.upper())
    # Sembol: büyük harfle ve kelime sınırında ('AAPL', '$AAPL'). 1-2 harfli semboller belirsiz: yalnızca '$' ile kabul.
    if len(symbol) >= 3:
        if re.search(rf"(?<![A-Za-z0-9])\$?{sym}(?![A-Za-z0-9])", text):
            return True
    elif re.search(rf"\${sym}(?![A-Za-z0-9])", text):
        return True
    for alias in aliases or []:
        if alias and re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", text, re.IGNORECASE):
            return True
    return False
