"""
Boru hattı için PostgreSQL advisory lock.

Zamanlayıcı konteyneri, API ve elle çalıştırma aynı anda tetiklense bile tek bir boru hattı çalışır.
Kilit oturum (session) seviyesindedir; bu yüzden işlem boyunca aynı bağlantı tutulur ve sonunda açıkça bırakılır.
"""
from contextlib import contextmanager

from db import get_db_connection
from logger import get_logger

log = get_logger("pipeline_lock")

PIPELINE_LOCK_KEY = 749051


class PipelineBusyError(RuntimeError):
    """Başka bir boru hattı çalışması zaten sürüyor."""


@contextmanager
def pipeline_lock():
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_try_advisory_lock(%s);", (PIPELINE_LOCK_KEY,))
            acquired = bool(cur.fetchone()[0])
        conn.commit()
        if not acquired:
            raise PipelineBusyError("Boru hattı zaten çalışıyor; bitmesini bekleyin.")
        try:
            yield
        finally:
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT pg_advisory_unlock(%s);", (PIPELINE_LOCK_KEY,))
                conn.commit()
            except Exception as exc:
                log.warning(f"Advisory lock bırakılamadı (bağlantı kapanınca otomatik düşer): {exc}")
