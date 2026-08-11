"""AgriGuard AI — SQLite persistence for scan history."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from config import DATA_DIR, DB_PATH


def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_connection():
    """Yield a SQLite connection with row factory enabled."""
    _ensure_data_dir()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if they do not exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                crop_type TEXT NOT NULL,
                location TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                disease_name TEXT NOT NULL,
                confidence REAL NOT NULL,
                health_score REAL NOT NULL,
                weather_summary TEXT,
                advisory_json TEXT NOT NULL,
                language TEXT DEFAULT 'en',
                demo_mode INTEGER DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_scan_created
            ON scan_history (created_at DESC)
            """
        )


def save_scan(
    *,
    crop_type: str,
    location: str,
    latitude: float | None,
    longitude: float | None,
    disease_name: str,
    confidence: float,
    health_score: float,
    weather_summary: str | None,
    advisory: dict[str, Any],
    language: str = "en",
    demo_mode: bool = False,
) -> int:
    """Persist a scan result and return the new row id."""
    init_db()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO scan_history (
                created_at, crop_type, location, latitude, longitude,
                disease_name, confidence, health_score, weather_summary,
                advisory_json, language, demo_mode
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.utcnow().isoformat(),
                crop_type,
                location,
                latitude,
                longitude,
                disease_name,
                confidence,
                health_score,
                weather_summary,
                json.dumps(advisory, ensure_ascii=False),
                language,
                1 if demo_mode else 0,
            ),
        )
        return int(cursor.lastrowid)


def get_recent_scans(limit: int = 10) -> list[dict[str, Any]]:
    """Return the most recent scan records."""
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, crop_type, location, disease_name,
                   confidence, health_score, weather_summary, language, demo_mode
            FROM scan_history
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_scan_by_id(scan_id: int) -> dict[str, Any] | None:
    """Fetch a single scan including full advisory JSON."""
    init_db()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM scan_history WHERE id = ?",
            (scan_id,),
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["advisory"] = json.loads(result.pop("advisory_json"))
    return result
