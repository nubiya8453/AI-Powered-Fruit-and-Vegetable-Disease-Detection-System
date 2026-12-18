"""SQLite database initialization and connection management."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterator

from flask import current_app, g, has_app_context

from backend.config import DATABASE_PATH


def get_db(db_path: Path | None = None) -> sqlite3.Connection:
    """Return a per-request SQLite connection with row factory and foreign keys enabled."""
    configured = (
        Path(current_app.config["DATABASE_PATH"])
        if has_app_context() and current_app.config.get("DATABASE_PATH")
        else None
    )
    target_path = db_path or configured or DATABASE_PATH
    if "_db_conn" not in g:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target_path), detect_types=sqlite3.PARSE_DECLTYPES)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        g._db_conn = conn
    return g._db_conn


def close_db(_exc: BaseException | None = None) -> None:
    conn = g.pop("_db_conn", None)
    if conn is not None:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create database tables if they do not already exist."""
    target_path = db_path or DATABASE_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path))
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            );

            CREATE TABLE IF NOT EXISTS password_resets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                token_hash TEXT NOT NULL UNIQUE,
                expires_at INTEGER NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                user_name TEXT NOT NULL,
                image_filename TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'upload',
                predicted_label TEXT NOT NULL,
                produce_name TEXT NOT NULL,
                condition TEXT NOT NULL,
                confidence REAL NOT NULL,
                healthy_pct REAL NOT NULL,
                unhealthy_pct REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_history_user_created
                ON prediction_history (user_id, id DESC);
            """
        )
        conn.commit()
    finally:
        conn.close()
