import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from api.routes import router
from api.settings import API_VERSION, get_cors_origins
from db import get_db_connection
from logger import get_logger
from migrate import run_migrations

log = get_logger("api")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("API_RUN_MIGRATIONS", "true").strip().lower() in ("1", "true", "yes"):
        try:
            run_migrations()
        except Exception as exc:
            log.error(f"Açılışta migration çalıştırılamadı: {exc}", exc_info=True)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Alpha Engine API",
        version=API_VERSION,
        description="Karar destek aracı. Yatırım tavsiyesi değildir.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_cors_origins(),
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["X-API-Key", "Content-Type"],
    )
    app.include_router(router)

    static_dir = Path(__file__).parent / "static"
    if static_dir.is_dir():
        app.mount("/dashboard", StaticFiles(directory=static_dir, html=True), name="dashboard")

        @app.get("/", include_in_schema=False)
        def root() -> RedirectResponse:
            return RedirectResponse(url="/dashboard/")

    @app.get("/health", tags=["health"])
    def health() -> dict:
        try:
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                    cur.fetchone()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Veritabanına ulaşılamıyor: {type(exc).__name__}")
        return {"status": "ok", "version": API_VERSION}

    return app


app = create_app()
