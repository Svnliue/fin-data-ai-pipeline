import time
from migrate import run_migrations
import fetch_prices
import fetch_news
import signal_engine
from app_state import save_state
from broker import execute_report_orders, get_broker, is_auto_trade_enabled, sync_broker_to_db
from notifier import send_telegram_alert
from pipeline_lock import pipeline_lock
from logger import get_logger

log = get_logger("pipeline_runner")


def _run_pipeline_body(skip_fetch: bool, notify: bool) -> dict:
    t0 = time.perf_counter()
    log.info("Uçtan Uca Kantitatif Boru Hattı Başlatıldı...")
    run_migrations()

    fetch_warnings: list[str] = []
    if not skip_fetch:
        price_result = fetch_prices.main() or {}
        failed = price_result.get("failed") or []
        if failed:
            fetch_warnings.append(f"Fiyat verisi çekilemeyen semboller: {', '.join(failed)} (eski veriyle analiz edildi)")
        try:
            fetch_news.main()
        except Exception as exc:
            log.error(f"Haber çekme adımı başarısız (analiz devam ediyor): {exc}")
            fetch_warnings.append("Haber çekme adımı başarısız oldu; duyarlılık eski haberlere dayanıyor.")

    broker = get_broker()
    broker_sync = None
    if broker is not None:
        try:
            broker_sync = sync_broker_to_db(broker)
            log.info(f"Alpaca Paper senkronize edildi: {broker_sync}")
        except Exception as exc:
            log.error(f"Alpaca senkronizasyonu başarısız (analiz devam ediyor): {exc}")
            fetch_warnings.append(f"Alpaca senkronizasyon hatası: {exc}")

    report = signal_engine.run_analysis(persist=True)
    if broker_sync is not None:
        report["broker_sync"] = broker_sync

    if broker is not None and is_auto_trade_enabled():
        try:
            exec_res = execute_report_orders(report, broker)
            report["broker_execution"] = exec_res
            for err in exec_res.get("errors") or []:
                fetch_warnings.append(f"Alpaca emir hatası ({err['symbol']} {err['action']}): {err['error']}")
            log.info(
                f"Alpaca oto-emir tamamlandı: {len(exec_res['executed'])} iletildi, "
                f"{len(exec_res['skipped'])} atlandı, {len(exec_res['errors'])} hata."
            )
        except Exception as exc:
            log.error(f"Alpaca oto-emir adımı başarısız: {exc}")
            fetch_warnings.append(f"Alpaca oto-emir hatası: {exc}")

    if fetch_warnings:
        report.setdefault("warnings", [])
        report["warnings"].extend(fetch_warnings)
        if notify:
            send_telegram_alert("⚠️ Veri uyarısı:\n" + "\n".join(fetch_warnings))
    try:
        save_state("latest_report", report)
    except Exception as exc:
        log.warning(f"Son rapor app_state'e kaydedilemedi (boru hattı devam ediyor): {exc}")
    if notify:
        send_telegram_alert(report)

    elapsed = round(time.perf_counter() - t0, 2)
    log.info(f"Boru Hattı Tamamlandı ({elapsed} sn)")
    return {"status": "ok", "elapsed_seconds": elapsed, "report": report}


def run_full_pipeline(skip_fetch: bool = False, notify: bool = True, use_lock: bool = True) -> dict:
    """use_lock=True iken aynı anda tek çalışma garanti edilir; meşgulse PipelineBusyError fırlatır."""
    if not use_lock:
        return _run_pipeline_body(skip_fetch, notify)
    with pipeline_lock():
        return _run_pipeline_body(skip_fetch, notify)


if __name__ == "__main__":
    run_full_pipeline()
