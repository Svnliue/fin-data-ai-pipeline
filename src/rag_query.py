from typing import TYPE_CHECKING
from db import get_db_connection
from config import EMBEDDING_MODEL

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def get_price_summary(symbol: str) -> dict | None:
    query = """
        WITH stats AS (
            SELECT
                FIRST_VALUE(close_price) OVER (ORDER BY price_date ASC) AS start_close,
                FIRST_VALUE(close_price) OVER (ORDER BY price_date DESC) AS end_close,
                MIN(low_price) OVER () AS min_low,
                MAX(high_price) OVER () AS max_high,
                COUNT(*) OVER () AS trading_days
            FROM market_prices
            WHERE symbol = %s
        )
        SELECT start_close, end_close, min_low, max_high, trading_days
        FROM stats
        LIMIT 1;
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (symbol,))
            row = cur.fetchone()

    if not row:
        return None

    start_c, end_c, min_l, max_h, days = row
    pct_change = ((float(end_c) - float(start_c)) / float(start_c)) * 100.0
    return {
        "symbol": symbol,
        "trading_days": days,
        "start_close": round(float(start_c), 2),
        "end_close": round(float(end_c), 2),
        "min_low": round(float(min_l), 2),
        "max_high": round(float(max_h), 2),
        "pct_change": round(pct_change, 2),
    }


def semantic_news_search(model: "SentenceTransformer", question: str, symbol: str | None = None, top_k: int = 3) -> list[dict]:
    vec = model.encode(question, normalize_embeddings=True).tolist()
    vec_str = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"

    if symbol:
        sql = """
            SELECT symbol, title, content, published_at,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM market_news
            WHERE symbol = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        params = (vec_str, symbol.upper(), vec_str, top_k)
    else:
        sql = """
            SELECT symbol, title, content, published_at,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM market_news
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """
        params = (vec_str, vec_str, top_k)

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

    return [
        {
            "symbol": r[0],
            "title": r[1],
            "content": r[2],
            "published_at": str(r[3]) if r[3] else "N/A",
            "similarity": round(float(r[4]), 4),
        }
        for r in rows
    ]


_EMBED_MODEL = None


def get_embedding_model() -> "SentenceTransformer":
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer

        _EMBED_MODEL = SentenceTransformer(EMBEDDING_MODEL)
    return _EMBED_MODEL


def get_recent_signals_context(symbol: str, limit: int = 5) -> list[dict]:
    """Sembolun son kayitli sinyallerini dondurur; DB hatasinda bos liste."""
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT signal_date, decision, decision_code, confidence_score::float,
                           close_price::float, stop_loss::float, take_profit::float, finbert_score::float
                    FROM signal_history
                    WHERE symbol = %s
                    ORDER BY signal_date DESC, id DESC
                    LIMIT %s;
                    """,
                    (symbol, int(limit)),
                )
                rows = cur.fetchall()
        return [
            {
                "signal_date": str(r[0]),
                "decision": r[1],
                "decision_code": r[2],
                "score": r[3],
                "close": r[4],
                "stop_loss": r[5],
                "take_profit": r[6],
                "sentiment": r[7],
            }
            for r in rows
        ]
    except Exception:
        return []


def build_guidance_summary(
    symbol: str | None,
    price_summary: dict | None,
    recent_signals: list[dict],
    news_hits: list[dict],
) -> str:
    """Teknik ozet, son sinyaller ve en alakali haberlerden deterministik Turkce yol gosterici ozet uretir."""
    parts: list[str] = []
    if symbol and recent_signals:
        latest = recent_signals[0]
        parts.append(
            f"{symbol} son karar ({latest['signal_date']}): {latest['decision']} "
            f"(Skor: {latest['score']:+.2f}, Stop: ${latest['stop_loss']:.2f}, Hedef: ${latest['take_profit']:.2f})."
            if latest.get("score") is not None and latest.get("stop_loss") is not None and latest.get("take_profit") is not None
            else f"{symbol} son karar ({latest['signal_date']}): {latest['decision']}."
        )
        if len(recent_signals) >= 2:
            prev_scores = [s["score"] for s in recent_signals[:3] if s.get("score") is not None]
            if len(prev_scores) >= 2:
                delta = prev_scores[0] - prev_scores[-1]
                trend_txt = "güçleniyor" if delta >= 0.5 else ("zayıflıyor" if delta <= -0.5 else "yatay seyrediyor")
                parts.append(f"Son {len(prev_scores)} seanslık sinyal skoru {trend_txt} ({prev_scores[-1]:+.2f} → {prev_scores[0]:+.2f}).")
    if price_summary:
        parts.append(
            f"Fiyat özeti ({price_summary.get('trading_days', 0)} gün): "
            f"Son ${price_summary.get('end_close')} (Dönem değişimi {price_summary.get('pct_change', 0):+.2f}%, "
            f"Dip ${price_summary.get('min_low')} / Zirve ${price_summary.get('max_high')})."
        )
    if news_hits:
        parts.append(f"Sorunuzla en ilişkili {len(news_hits)} haber bulundu; en yakın başlık: \"{news_hits[0].get('title', '')}\".")
    else:
        parts.append("Veritabanında bu sorguyla eşleşen yakın tarihli haber bulunamadı.")
    return " ".join(parts)


def query_financial_rag(question: str, symbol: str | None = None, top_k: int = 3) -> dict:
    """FastAPI ve CLI tarafindan cagrilabilen yapilandirilmis RAG sorgu servisi."""
    clean_sym = symbol.strip().upper() if symbol and symbol.strip() else None
    model = get_embedding_model()
    price_summary = get_price_summary(clean_sym) if clean_sym else None
    recent_signals = get_recent_signals_context(clean_sym, limit=5) if clean_sym else []
    news_hits = semantic_news_search(model, question.strip(), symbol=clean_sym, top_k=top_k)
    return {
        "question": question.strip(),
        "symbol": clean_sym,
        "price_summary": price_summary,
        "latest_signal": recent_signals[0] if recent_signals else None,
        "recent_signals": recent_signals,
        "guidance": build_guidance_summary(clean_sym, price_summary, recent_signals, news_hits),
        "news": news_hits,
    }


def main():
    model = get_embedding_model()
    print("\n--- Hibrit Finansal RAG Sorgu Motoru Hazır (Çıkmak için 'q') ---")

    while True:
        q = input("\nSorunuz: ").strip()
        if q.lower() in {"q", "quit", "exit"}:
            break
        if not q:
            continue

        sym_input = input("Hisse filtresi (Örn: NVDA, AAPL veya tümü için Enter): ").strip().upper()
        sym = sym_input if sym_input else None

        if sym:
            summary = get_price_summary(sym)
            if summary:
                print(
                    f"\n[FİYAT ÖZETİ - {sym}] {summary['trading_days']} gün | "
                    f"Başlangıç: ${summary['start_close']} -> Son: ${summary['end_close']} "
                    f"({summary['pct_change']:+.2f}%) | Dip: ${summary['min_low']} | Zirve: ${summary['max_high']}"
                )

        hits = semantic_news_search(model, q, symbol=sym, top_k=3)
        print("\n[EN İLGİLİ HABERLER]")
        for i, h in enumerate(hits, 1):
            print(f"{i}. [{h['symbol']}] (Benzerlik: {h['similarity']}) {h['title']}")


if __name__ == "__main__":
    main()
