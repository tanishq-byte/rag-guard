"""Thread-safe SQLite audit log. Never breaks the main guard path."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from typing import Any, Optional

logger = logging.getLogger("rag_guard.logger")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    allowed INTEGER NOT NULL,
    score REAL,
    reason TEXT,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts);
"""


class AuditLogger:
    """Auto-creating SQLite audit log. All failures degrade to stderr warnings."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._local = threading.local()
        self._write_lock = threading.Lock()
        if db_path:
            try:
                parent = os.path.dirname(os.path.abspath(db_path))
                os.makedirs(parent, exist_ok=True)
                with self._conn() as conn:
                    conn.executescript(_SCHEMA)
            except sqlite3.Error as exc:
                logger.warning("audit log init failed (%s); logging disabled", exc)
                self.db_path = ""

    def _conn(self) -> sqlite3.Connection:
        # One connection per thread; sqlite connections aren't thread-safe to share.
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, timeout=5.0)
            self._local.conn = conn
        return conn

    def log(
        self,
        kind: str,
        allowed: bool,
        score: Optional[float] = None,
        reason: str = "",
        detail: Optional[dict[str, Any]] = None,
    ) -> None:
        """Best-effort insert; failures emit a stderr warning and are dropped."""
        if not self.db_path:
            return
        try:
            with self._write_lock:
                with self._conn() as conn:
                    conn.execute(
                        "INSERT INTO audit_log (ts, kind, allowed, score, reason, detail) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            time.time(),
                            kind,
                            int(allowed),
                            score,
                            reason,
                            json.dumps(detail) if detail else None,
                        ),
                    )
        except (sqlite3.Error, TypeError, ValueError) as exc:
            logger.warning("audit log write failed: %s", exc)

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Read last N entries (for debugging/CLI)."""
        if not self.db_path:
            return []
        try:
            with self._conn() as conn:
                rows = conn.execute(
                    "SELECT ts, kind, allowed, score, reason, detail FROM audit_log "
                    "ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                {
                    "ts": r[0],
                    "kind": r[1],
                    "allowed": bool(r[2]),
                    "score": r[3],
                    "reason": r[4],
                    "detail": json.loads(r[5]) if r[5] else None,
                }
                for r in rows
            ]
        except sqlite3.Error as exc:
            logger.warning("audit log read failed: %s", exc)
            return []

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            self._local.conn = None
