"""
Açık pozisyon akışının uçtan uca denemesi (GERÇEK Postgres, GEÇİCİ veritabanı).

Gerçek veritabanına DOKUNMAZ: `fin_e2e_test` adında ayrı bir veritabanı oluşturur, sahte (sentetik) fiyatlarla
şu akışı dener ve sonunda veritabanını siler:

  1) Alım kaydı            -> portfolio_cli.buy_position
  2) Normal gün            -> beklenen karar TUT (HOLD)
  3) Hedefe yaklaşan gün   -> beklenen karar KISMİ KÂR AL (PARTIAL_EXIT)
  4) Kısmi satış           -> kalan adet ve gerçekleşen K/Z doğru mu
  5) Stop altına çöküş     -> beklenen karar KAPAT (EXIT)
  6) Kalanı satış          -> pozisyon kapanır, işlem defteri ve portföy görünümü tutarlı mı
  7) Pozisyonsuz analiz    -> hata vermeden çalışır mı

Çalıştırma (proje klasöründe, venv açıkken, veritabanı konteyneri çalışırken):
    python scripts/e2e_portfolio_check.py
    python scripts/e2e_portfolio_check.py --keep     # test veritabanını silme (inceleme için)

Not: Karar adımları (2, 3, 5) motorun gerçek kurallarına göre beklenen sonucu kontrol eder. Bir adım başarısız olursa
çıktıdaki "karar" satırı neden olduğunu gösterir; bu bir hata ya da beklentinin yanlış olduğu anlamına gelebilir.
"""
import argparse
import os
import random
import sys
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

TEST_DB = "fin_e2e_test"
REAL_DB = os.getenv("POSTGRES_DB")
if not REAL_DB:
    sys.exit("POSTGRES_DB .env içinde tanımlı değil.")
if REAL_DB == TEST_DB:
    sys.exit("Gerçek veritabanı adı test veritabanı adıyla aynı; güvenlik için durduruldu.")

# Proje modülleri import edilmeden ÖNCE: tüm bağlantılar test veritabanına gitsin.
os.environ["POSTGRES_DB"] = TEST_DB
os.environ.setdefault("PGCONNECT_TIMEOUT", "10")  # takılı bağlantı 10 sn sonra açık hata versin

import logging  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s: %(message)s")

import psycopg  # noqa: E402

SYMBOL = "E2ETST"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'GEÇTİ' if ok else 'KALDI'}] {name}" + (f" -> {detail}" if detail else ""))
    return bool(ok)


def admin_conn():
    conninfo = (
        f"host={os.getenv('POSTGRES_HOST', 'localhost')} port={os.getenv('POSTGRES_PORT', '5433')} "
        f"dbname=postgres user={os.getenv('POSTGRES_USER')} password={os.getenv('POSTGRES_PASSWORD')}"
    )
    return psycopg.connect(conninfo, autocommit=True)


def recreate_test_db() -> None:
    with admin_conn() as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{TEST_DB}" WITH (FORCE)')
        conn.execute(f'CREATE DATABASE "{TEST_DB}"')


def drop_test_db() -> None:
    try:
        import db

        if db._pool is not None:
            db._pool.close()
            db._pool = None
    except Exception:
        pass
    with admin_conn() as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{TEST_DB}" WITH (FORCE)')


def last_weekday_before_today() -> date:
    d = date.today() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def next_weekday(d: date) -> date:
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def weekdays_back(end: date, n: int) -> list[date]:
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return sorted(out)


def synthetic_series(days: list[date], start: float, drift: float, seed: int, noise: float = 0.0015) -> list[tuple]:
    """(date, open, high, low, close, volume) - istikrarlı yükseliş (düşük gürültü), deterministik.
    Gürültü küçük tutulur ki fiyat SMA20/SMA50 üstünde kalsın ve 'normal gün' senaryosu belirgin biçimde TUT çıksın."""
    rng = random.Random(seed)
    rows, px = [], start
    for d in days:
        o = px
        c = max(1.0, px * (1.0 + drift + rng.uniform(-noise, noise)))
        hi = max(o, c) * (1.0 + rng.uniform(0.001, 0.006))
        lo = min(o, c) * (1.0 - rng.uniform(0.001, 0.006))
        rows.append((d, round(o, 4), round(hi, 4), round(lo, 4), round(c, 4), int(rng.uniform(8e6, 1.2e7))))
        px = c
    return rows


def insert_prices(symbol: str, rows: list[tuple]) -> None:
    import db

    with db.get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO market_prices (symbol, price_date, open_price, high_price, low_price, close_price, volume)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (symbol, price_date) DO NOTHING;
                """,
                [(symbol, *r) for r in rows],
            )
        conn.commit()


def extend_benchmark(day: date, drift: float = 0.0008) -> None:
    """Benchmark serisini son kapanıştan devam ettirir (kopukluk olmasın)."""
    from config import BENCHMARK_SYMBOL

    last = float(query_one("SELECT close_price::float FROM market_prices WHERE symbol=%s ORDER BY price_date DESC LIMIT 1;", (BENCHMARK_SYMBOL,))[0])
    c = round(last * (1.0 + drift), 4)
    insert_prices(BENCHMARK_SYMBOL, [(day, round(last, 4), round(c * 1.002, 4), round(last * 0.998, 4), c, 30_000_000)])


def query_one(sql: str, params: tuple = ()):
    import db

    with db.get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone()


def analyze_and_find(symbol: str) -> tuple[dict, dict | None]:
    import signal_engine
    from app_state import save_state

    report = signal_engine.run_analysis(persist=True)
    save_state("latest_report", report)
    item = next((x for x in (report.get("portfolio") or []) if x.get("symbol") == symbol), None)
    return report, item


def main() -> int:
    parser = argparse.ArgumentParser(description="Açık pozisyon akışı uçtan uca deneme (geçici veritabanı)")
    parser.add_argument("--keep", action="store_true", help="Test veritabanını silme")
    args = parser.parse_args()

    print(f"Test veritabanı oluşturuluyor: {TEST_DB} (gerçek veritabanı '{REAL_DB}' kullanılmıyor)")
    recreate_test_db()
    try:
        return run_steps()
    finally:
        if args.keep:
            print(f"\n--keep: '{TEST_DB}' silinmedi. İşin bitince: docker exec -i fin_postgres_db dropdb -U {os.getenv('POSTGRES_USER')} {TEST_DB}")
        else:
            drop_test_db()
            print(f"\nTest veritabanı silindi.")


def run_steps() -> int:
    import db  # noqa: F401  (bağlantı havuzu test veritabanına açılır)

    # Ön kontrol: havuzdan bağımsız, doğrudan bağlantı. Asıl hata nedeni burada açıkça görünür.
    conninfo = db._build_conninfo()
    safe = conninfo.split(" password=")[0]
    print(f"Bağlantı deneniyor: {safe}")
    try:
        with psycopg.connect(conninfo, connect_timeout=10) as probe:
            probe.execute("SELECT 1")
        print("  doğrudan bağlantı: tamam")
    except Exception as exc:
        print(f"  doğrudan bağlantı BAŞARISIZ: {type(exc).__name__}: {exc}")
        raise
    import portfolio_cli
    import signal_engine
    from api import services
    from config import BENCHMARK_SYMBOL
    from migrate import run_migrations

    # Ağ gerektirmesin: sahte sembolün bilanço tarihi yok.
    signal_engine.get_days_to_earnings = lambda *a, **k: None

    print("\n[1] Şema ve sentetik veri")
    schema_sql = (ROOT / "docker" / "init.sql").read_text(encoding="utf-8")
    with db.get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(schema_sql)
        conn.commit()
    run_migrations()
    with db.get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM watchlist;")
            cur.execute("INSERT INTO watchlist (symbol, asset_type, is_active) VALUES (%s, 'STOCK', TRUE);", (SYMBOL,))
        conn.commit()

    d0 = last_weekday_before_today()
    days = weekdays_back(d0, 260)
    insert_prices(SYMBOL, synthetic_series(days, 100.0, 0.0012, seed=11))
    insert_prices(BENCHMARK_SYMBOL, synthetic_series(days, 400.0, 0.0008, seed=5))
    last_close = float(query_one("SELECT close_price::float FROM market_prices WHERE symbol=%s ORDER BY price_date DESC LIMIT 1;", (SYMBOL,))[0])
    check("Sentetik fiyatlar yüklendi", last_close > 0, f"son kapanış {last_close:.2f}, tarih {d0}")

    # ---- 2) Alım ----
    print("\n[2] Alım kaydı")
    shares = 10
    buy = portfolio_cli.buy_position(SYMBOL, shares, round(last_close, 2))
    check("Alım 'opened' döndü", buy.get("action") == "opened", str(buy))
    pos = query_one("SELECT shares::float, entry_price::float, stop_loss::float, tp1::float, tp2::float FROM portfolio_positions WHERE symbol=%s;", (SYMBOL,))
    check("Pozisyon veritabanında", pos is not None and abs(pos[0] - shares) < 1e-9, str(pos))
    entry, stop, tp1 = pos[1], pos[2], pos[3]
    check("Stop girişin altında, hedef üstünde", stop < entry < tp1, f"stop {stop} < giriş {entry} < tp1 {tp1}")

    # ---- 3) Normal gün: TUT ----
    print("\n[3] Normal gün analizi")
    report, item = analyze_and_find(SYMBOL)
    check("Rapora pozisyon girdi", item is not None)
    if item:
        print(f"      karar: {item['decision']}")
        check("Beklenen karar TUT (HOLD)", item["decision_code"] == "HOLD", f"kod={item['decision_code']}")
    view = services.portfolio_view()
    p0 = next((x for x in view["positions"] if x["symbol"] == SYMBOL), None)
    check("Portföy görünümü pozisyon + öneriyi birleştirdi", bool(p0 and p0.get("advice")), str(p0.get("advice") if p0 else None))
    check("Yatırılan tutar doğru", abs(view["capital"]["invested_cost"] - shares * entry) < 0.05, f"{view['capital']['invested_cost']}")

    # ---- 4) Hedefe yaklaşan gün: KISMİ KÂR AL ----
    print("\n[4] Kısmi kâr günü")
    d1 = next_weekday(d0)
    spike_close = round(tp1 * 1.01, 4)
    insert_prices(SYMBOL, [(d1, round(last_close, 4), round(spike_close * 1.003, 4), round(last_close * 0.995, 4), spike_close, 12_000_000)])
    extend_benchmark(d1)
    report, item = analyze_and_find(SYMBOL)
    if item:
        print(f"      karar: {item['decision']}")
        check("Beklenen karar KISMİ KÂR AL (PARTIAL_EXIT)", item["decision_code"] == "PARTIAL_EXIT", f"kod={item['decision_code']}")
    else:
        check("Rapora pozisyon girdi (kısmi kâr günü)", False)

    # ---- 5) Kısmi satış ----
    print("\n[5] Kısmi satış")
    sell1 = portfolio_cli.sell_position(SYMBOL, 4, spike_close)
    expected_pnl = 4 * (spike_close - entry)
    check("Kalan adet 6", abs(sell1["remaining_shares"] - 6) < 1e-9, str(sell1))
    check("Gerçekleşen K/Z doğru", abs(sell1["realized_pnl"] - expected_pnl) < 0.05, f"{sell1['realized_pnl']} ~ {expected_pnl:.2f}")
    check("Pozisyon tam kapanmadı", sell1["closed_fully"] is False)

    # ---- 6) Stop altına çöküş: KAPAT ----
    print("\n[6] Stop altı çöküş günü")
    stop_now = float(query_one("SELECT stop_loss::float FROM portfolio_positions WHERE symbol=%s;", (SYMBOL,))[0])
    d2 = next_weekday(d1)
    crash_close = round(stop_now * 0.90, 4)
    insert_prices(SYMBOL, [(d2, round(spike_close, 4), round(spike_close, 4), round(crash_close * 0.99, 4), crash_close, 25_000_000)])
    extend_benchmark(d2)
    report, item = analyze_and_find(SYMBOL)
    if item:
        print(f"      karar: {item['decision']}")
        check("Beklenen karar KAPAT (EXIT)", item["decision_code"] == "EXIT", f"kod={item['decision_code']}")
    else:
        check("Rapora pozisyon girdi (çöküş günü)", False)

    # ---- 7) Kalanı sat ----
    print("\n[7] Kalan pozisyonun satışı")
    sell2 = portfolio_cli.sell_position(SYMBOL)  # fiyat verilmezse son kapanış
    check("Pozisyon tamamen kapandı", sell2["closed_fully"] is True, str(sell2))
    check("Çöküşte kalan satış zararda", sell2["realized_pnl"] < 0, f"{sell2['realized_pnl']}")
    n_trades = int(query_one("SELECT COUNT(*) FROM trades WHERE symbol=%s;", (SYMBOL,))[0])
    n_pos = int(query_one("SELECT COUNT(*) FROM portfolio_positions;")[0])
    check("İşlem defterinde 2 kayıt", n_trades == 2, f"{n_trades}")
    check("Açık pozisyon kalmadı", n_pos == 0, f"{n_pos}")
    total_pnl = float(query_one("SELECT COALESCE(SUM(realized_pnl),0)::float FROM trades;")[0])
    check("Toplam K/Z iki satışın toplamı", abs(total_pnl - (sell1["realized_pnl"] + sell2["realized_pnl"])) < 0.05, f"{total_pnl:.2f}")
    view2 = services.portfolio_view()
    check("Portföy görünümü boş", view2["positions"] == [])
    check("Etkin sermaye = taban + gerçekleşen K/Z", abs(view2["capital"]["effective_capital"] - (view2["capital"]["base_capital"] + total_pnl)) < 0.05, str(view2["capital"]))
    ledger = services.trades_ledger(10)
    check("İşlem defteri servisi çalışıyor", isinstance(ledger, dict))

    # ---- 8) Pozisyonsuz analiz ----
    print("\n[8] Pozisyonsuz analiz")
    report, item = analyze_and_find(SYMBOL)
    check("Pozisyonsuz analiz hatasız, portföy boş", item is None and (report.get("portfolio") or []) == [])

    failed = [r for r in RESULTS if not r[1]]
    print("\n" + "=" * 60)
    print(f"SONUÇ: {len(RESULTS) - len(failed)}/{len(RESULTS)} kontrol geçti")
    for name, _, detail in failed:
        print(f"  KALDI: {name} -> {detail}")
    print("=" * 60)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"\nBeklenmeyen hata: {exc}")
        code = 2
    sys.exit(code)
