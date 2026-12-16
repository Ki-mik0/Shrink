"""SQLite: one migration list, one dependency.

Append a script to MIGRATIONS to change the schema; never edit old ones. The number
of applied scripts lives in PRAGMA user_version. Timestamps are `utc_now()` strings.
"""

import sqlite3
from collections.abc import Iterator
from datetime import datetime, timezone

from fastapi import Request

MIGRATIONS = [
    """
    CREATE TABLE search_log (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        query      TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE price_history (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        store       TEXT    NOT NULL,
        product_key TEXT    NOT NULL,
        price_cents INTEGER NOT NULL,
        recorded_at TEXT    NOT NULL
    );
    CREATE INDEX price_history_key ON price_history(product_key, id);
    """,
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def open_db(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    for number, script in enumerate(MIGRATIONS, start=1):
        if number > version:
            conn.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {number};\nCOMMIT;")
    return conn


def get_db(request: Request) -> Iterator[sqlite3.Connection]:
    """Dependency: the application's connection; commits after a normal return."""
    conn: sqlite3.Connection = request.app.state.db
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
