from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import __version__, errors
from app.db import open_db
from app.fetching import Fetcher, http_fetcher
from app.routers import compare, health

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


def create_app(db_path: str = "pricewatch.sqlite3", fetcher: Fetcher | None = None) -> FastAPI:
    app = FastAPI(title="Pricewatch", version=__version__)
    app.state.db = open_db(db_path)
    app.state.fetcher = fetcher or http_fetcher
    errors.install(app)
    app.include_router(health.router)
    app.include_router(compare.router)
    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app
