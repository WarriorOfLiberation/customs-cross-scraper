"""Storage helpers: atomic JSON writes and SQLite index DB."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RULINGS_DIR = DATA_DIR / "rulings"
ERRORS_DIR = DATA_DIR / "errors"
DB_PATH = DATA_DIR / "index.sqlite"
SCHEMA_PATH = ROOT / "lib" / "schema.sql"
LOG_PATH = DATA_DIR / "scrape.log"


def init_dirs() -> None:
    RULINGS_DIR.mkdir(parents=True, exist_ok=True)
    ERRORS_DIR.mkdir(parents=True, exist_ok=True)


def init_db() -> sqlite3.Connection:
    init_dirs()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    with open(SCHEMA_PATH) as f:
        conn.executescript(f.read())
    conn.commit()
    return conn


def ruling_path(ruling_number: str) -> Path:
    return RULINGS_DIR / f"{ruling_number}.json"


def error_path(ruling_number: str) -> Path:
    return ERRORS_DIR / f"{ruling_number}.raw"


def is_fetched(ruling_number: str) -> bool:
    return ruling_path(ruling_number).exists()


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON to a temp file, then atomic-rename so a kill mid-write never produces a half-file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    tmp.replace(path)


def upsert_ruling(conn: sqlite3.Connection, payload: dict[str, Any], http_status: int, source_stage: str,
                  json_path: str | None) -> None:
    conn.execute(
        """
        INSERT INTO rulings (ruling_number, collection, ruling_date, subject, categories, tariffs_json,
                             http_status, fetched_at, source_stage, json_path, incomplete_citation_network)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
        ON CONFLICT(ruling_number) DO UPDATE SET
          collection = excluded.collection,
          ruling_date = excluded.ruling_date,
          subject = excluded.subject,
          categories = excluded.categories,
          tariffs_json = excluded.tariffs_json,
          http_status = excluded.http_status,
          fetched_at = excluded.fetched_at,
          source_stage = COALESCE(rulings.source_stage, excluded.source_stage),
          json_path = excluded.json_path
        """,
        (
            payload.get("rulingNumber"),
            payload.get("collection"),
            payload.get("rulingDate"),
            payload.get("subject"),
            payload.get("categories"),
            json.dumps(payload.get("tariffs") or []),
            http_status,
            datetime.now(timezone.utc).isoformat(),
            source_stage,
            json_path,
        ),
    )


def insert_404(conn: sqlite3.Connection, ruling_number: str, source_stage: str) -> None:
    conn.execute(
        """
        INSERT INTO rulings (ruling_number, http_status, fetched_at, source_stage)
        VALUES (?, 404, ?, ?)
        ON CONFLICT(ruling_number) DO UPDATE SET
          http_status = 404,
          fetched_at = excluded.fetched_at
        """,
        (ruling_number, datetime.now(timezone.utc).isoformat(), source_stage),
    )


def append_log(line: dict[str, Any]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), **line}) + "\n")


def load_ruling_json(ruling_number: str) -> dict[str, Any] | None:
    p = ruling_path(ruling_number)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)
