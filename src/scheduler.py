from notifier import send_telegram_alert
import time
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo
import schedule
from pipeline_runner import run_full_pipeline
from pipeline_lock import PipelineBusyError
from config import SCHEDULE_TIME
from logger import get_logger
from market_calendar import is_nyse_holiday as _is_nyse_holiday

log = get_logger("scheduler")
NY_TZ = ZoneInfo("America/New_York")


def _parse_run_time() -> tuple:
    hh, mm = SCHEDULE_TIME.split(":")
    return int(hh), int(mm)


def last_completed_session(now_ny: datetime) -> date:
    """16:15 NY gecmis olan en son NYSE islem gunu."""
    hh, mm = _parse_run_time()
    d = now_ny.date()
    if (now_ny.hour, now_ny.minute) < (hh, mm):
        d -= timedelta(days=1)
    while d.weekday() >= 5 or _is_nyse_holiday(d):
        d -= timedelta(days=1)
    return d


def needs_catch_up(latest_signal_date, now_ny: datetime) -> bool:
    """Tamamlanmis son seans icin sinyal yoksa True (kacirilan calisma)."""
    if latest_signal_date is None:
        return True
    if hasattr(latest_signal_date, "date") and not isinstance(latest_signal_date, date):
        latest_signal_date = latest_signal_date.date()
    return latest_signal_date < last_completed_session(now_ny)


def _latest_signal_date():
    from db import get_db_connection
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT MAX(signal_date) FROM signal_history;")
            row = cur.fetchone()
    return row[0] if row else None


def _run_job_body() -> None:
    try:
        run_full_pipeline(skip_fetch=False, notify=True)
    except PipelineBusyError as exc:
        log.info(f"Zamanlanmis gorev atlandi: {exc}")
    except Exception as exc:
        try:
            send_telegram_alert(f"Pipeline hatası: {exc}")
        except Exception as notify_exc:
            log.error(f"Hata bildirimi gonderilemedi: {notify_exc}")
        log.error(f"Zamanlanmis gorev hatasi: {exc}", exc_info=True)


def job() -> None:
    now_ny = datetime.now(NY_TZ)
    if now_ny.weekday() >= 5 or _is_nyse_holiday(now_ny.date()):
        log.info(f"NYSE kapali ({now_ny.date()}), calisma atlandi.")
        return

    log.info(f"Zamanlanmis gorev tetiklendi (NY: {now_ny.strftime('%Y-%m-%d %H:%M %Z')})")
    _run_job_body()


def catch_up_if_missed() -> None:
    """Acilista: son tamamlanan seans icin analiz yoksa bir kez calistir."""
    try:
        now_ny = datetime.now(NY_TZ)
        latest = _latest_signal_date()
        if not needs_catch_up(latest, now_ny):
            log.info(f"Telafi gerekmiyor (son sinyal: {latest}).")
            return
        log.info(
            f"Kacirilan calisma tespit edildi (son sinyal: {latest}, "
            f"beklenen seans: {last_completed_session(now_ny)}). Telafi calismasi basliyor."
        )
    except Exception as exc:
        log.error(f"Telafi kontrolu basarisiz: {exc}", exc_info=True)
        return
    _run_job_body()


def _wait_for_db(max_wait_sec: int = 60, interval_sec: int = 3) -> bool:
    """Baslangicta sabit 60 sn beklemek yerine DB hazir olana kadar yoklar."""
    from db import get_db_connection
    deadline = time.monotonic() + max_wait_sec
    while time.monotonic() < deadline:
        try:
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                    cur.fetchone()
            return True
        except Exception:
            time.sleep(interval_sec)
    log.warning(f"Veritabani {max_wait_sec} sn icinde hazir olmadi; zamanlayici yine de devam ediyor.")
    return False


def main() -> None:
    schedule.every().day.at(SCHEDULE_TIME, "America/New_York").do(job)
    log.info(f"Otonom Zamanlayici aktif: Her NYSE islem gunu {SCHEDULE_TIME} America/New_York.")
    _wait_for_db(max_wait_sec=60)
    catch_up_if_missed()
    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    main()
