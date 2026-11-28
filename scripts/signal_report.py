import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from db import get_db_connection


def main() -> None:
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    signal_date,
                    COUNT(*) AS total_signals,
                    COUNT(*) FILTER (WHERE decision LIKE 'AL%' OR decision LIKE 'GÜÇLÜ AL%') AS buy_signals,
                    COUNT(*) FILTER (WHERE decision LIKE 'BEKLE%') AS blocked_signals,
                    COUNT(*) FILTER (WHERE outcome_5d_pct IS NOT NULL) AS filled_5d,
                    ROUND(AVG(outcome_5d_pct)::numeric, 2) AS avg_5d_pct,
                    COUNT(*) FILTER (WHERE outcome_10d_pct IS NOT NULL) AS filled_10d,
                    ROUND(AVG(outcome_10d_pct)::numeric, 2) AS avg_10d_pct
                FROM signal_history
                GROUP BY signal_date
                ORDER BY signal_date DESC
                LIMIT 10;
            """)
            rows = cur.fetchall()

            cur.execute("""
                SELECT signal_date, symbol, decision, close_price::float, finbert_score::float, outcome_5d_pct::float, outcome_10d_pct::float
                FROM signal_history
                ORDER BY signal_date DESC, symbol ASC
                LIMIT 20;
            """)
            recent = cur.fetchall()

    print("\n=== GÜNLÜK SİNYAL VE İLERİ TEST ÖZETİ ===")
    for dt, tot, buy, blk, f5, a5, f10, a10 in rows:
        a5_str = f"{float(a5):+.2f}%" if a5 is not None else "N/A"
        a10_str = f"{float(a10):+.2f}%" if a10 is not None else "N/A"
        print(f"{dt} | Toplam: {tot:<2} | AL/GÜÇLÜ: {buy:<2} | Kilitli: {blk:<2} | 5g Dolu: {f5:<2} (Ort: {a5_str:>7}) | 10g Dolu: {f10:<2} (Ort: {a10_str:>7})")

    print("\n=== SON KAYITLAR (İLERİ TEST DURUMU) ===")
    for dt, sym, dec, px, sent, o5, o10 in recent:
        o5_str = f"{o5:+.2f}%" if o5 is not None else "Bekliyor"
        o10_str = f"{o10:+.2f}%" if o10 is not None else "Bekliyor"
        sent_str = f"{sent:+.3f}" if sent is not None else "N/A"
        print(f"{dt} | {sym:<6} | Fiyat: ${px:<8.2f} | FinBERT: {sent_str:>7} | 5g: {o5_str:<8} | 10g: {o10_str:<8} | {dec}")


if __name__ == "__main__":
    main()
