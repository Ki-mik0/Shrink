"""create_app(db_path=":memory:", fetcher=None) builds the application.

Routers are plain modules in app/routers; add one `app.include_router(...)` line below.
`app.state.fetcher` is what routers call to get a store page (see app/fetching.py).
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import __version__, errors
from app.db import open_db
from app.fetching import Fetcher, http_fetcher
from app.routers import health

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


def create_app(db_path: str = "pricewatch.sqlite3", fetcher: Fetcher | None = None) -> FastAPI:
    app = FastAPI(title="Pricewatch", version=__version__)
    app.state.db = open_db(db_path)
    app.state.fetcher = fetcher or http_fetcher
    errors.install(app)

    app.include_router(health.router)
    # New routers go here.

    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app
