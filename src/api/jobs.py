"""Arka plan işleri (boru hattı, backtest). Her tür için aynı anda tek iş; durum bellekte tutulur."""
import threading
import uuid
from datetime import datetime, timezone
from typing import Callable

from logger import get_logger

log = get_logger("api.jobs")


class JobAlreadyRunningError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}

    def start(self, kind: str, fn: Callable[..., dict | None], *args, **kwargs) -> dict:
        with self._lock:
            current = self._jobs.get(kind)
            if current and current["status"] in ("queued", "running"):
                raise JobAlreadyRunningError(f"'{kind}' işi zaten çalışıyor (id={current['id']}).")
            job = {
                "id": uuid.uuid4().hex[:12],
                "kind": kind,
                "status": "queued",
                "created_at": _now(),
                "started_at": None,
                "finished_at": None,
                "error": None,
                "summary": None,
            }
            self._jobs[kind] = job
        thread = threading.Thread(target=self._run, args=(kind, job["id"], fn, args, kwargs), daemon=True, name=f"job-{kind}")
        thread.start()
        return self.get(kind) or job

    def _update(self, kind: str, job_id: str, **fields) -> None:
        with self._lock:
            job = self._jobs.get(kind)
            if job and job["id"] == job_id:
                job.update(fields)

    def _run(self, kind: str, job_id: str, fn: Callable, args: tuple, kwargs: dict) -> None:
        self._update(kind, job_id, status="running", started_at=_now())
        try:
            summary = fn(*args, **kwargs)
            self._update(kind, job_id, status="done", summary=summary, finished_at=_now())
        except Exception as exc:
            log.error(f"İş başarısız ({kind}): {exc}", exc_info=True)
            self._update(kind, job_id, status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=_now())

    def get(self, kind: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(kind)
            return dict(job) if job else None


jobs = JobManager()
