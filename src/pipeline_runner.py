import time
from migrate import run_migrations
import fetch_prices
import fetch_news
import signal_engine
from app_state import save_state
from notifier import send_telegram_alert
from pipeline_lock import pipeline_lock
from logger import get_logger

log = get_logger("pipeline_runner")


def _run_pipeline_body(skip_fetch: bool, notify: bool) -> dict:
    t0 = time.perf_counter()
    log.info("Uçtan Uca Kantitatif Boru Hattı Başlatıldı...")
    run_migrations()

    if not skip_fetch:
        fetch_prices.main()
        fetch_news.main()

    report = signal_engine.run_analysis(persist=True)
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
