"""Spans kept in a SQLite file: what each turn did, for a host to show later.

    TracingMiddleware.export_to(SQLiteSpanExporter("sessions.db"))

Needs the OpenTelemetry SDK (the ``tracing`` or ``cli`` extra).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import typing as t
from collections.abc import Sequence
from pathlib import Path

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from pydantic import BaseModel


class SavedSpan(BaseModel):
    """One span as it was kept."""

    trace_id: str
    span_id: str
    parent_id: str | None  # None: the turn itself
    name: str
    started_ns: int
    ended_ns: int
    status: str  # UNSET, OK or ERROR
    attributes: dict[str, t.Any]


class SQLiteSpanExporter(SpanExporter):
    """Keeps every finished span in a SQLite file, so a host can show what a turn did."""

    SCHEMA: t.ClassVar[str] = """
    CREATE TABLE IF NOT EXISTS spans (
        trace_id   TEXT NOT NULL,
        span_id    TEXT NOT NULL,
        parent_id  TEXT,
        name       TEXT NOT NULL,
        started_ns INTEGER NOT NULL,
        ended_ns   INTEGER NOT NULL,
        status     TEXT NOT NULL,
        user_id    TEXT,
        session_id TEXT,
        attributes TEXT NOT NULL,
        PRIMARY KEY (trace_id, span_id)
    );
    CREATE INDEX IF NOT EXISTS spans_of_session ON spans (user_id, session_id, started_ns);
    """
    FIELDS: t.ClassVar[str] = "trace_id, span_id, parent_id, name, started_ns, ended_ns, status, attributes"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(self.SCHEMA)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Called by OpenTelemetry with the spans that ended; a failed write
        loses them, not the turn."""
        rows: list[tuple[t.Any, ...]] = []
        for span in spans:
            attributes = dict(span.attributes or {})
            context = span.get_span_context()
            if context is None:
                continue
            rows.append((
                f"{context.trace_id:032x}", f"{context.span_id:016x}",
                f"{span.parent.span_id:016x}" if span.parent else None,
                span.name, span.start_time or 0, span.end_time or 0, span.status.status_code.name,
                attributes.get("user.id"), attributes.get("session.id"),
                json.dumps(attributes, default=str),
            ))
        try:
            with self._lock, self._db:
                self._db.executemany(
                    "INSERT OR REPLACE INTO spans VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows
                )
        except sqlite3.Error:
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        with self._lock:
            self._db.close()

    def turns(self, user_id: str, session_id: str, limit: int = 50) -> list[SavedSpan]:
        """The turns of one conversation, the newest first."""
        return self._read(
            "WHERE parent_id IS NULL AND user_id = ? AND session_id = ? ORDER BY started_ns DESC LIMIT ?",
            (user_id, session_id, limit),
        )

    def spans(self, trace_id: str) -> list[SavedSpan]:
        """Every span of one turn, in the order they started."""
        return self._read("WHERE trace_id = ? ORDER BY started_ns", (trace_id,))

    def _read(self, where: str, values: tuple[t.Any, ...]) -> list[SavedSpan]:
        with self._lock:
            rows = self._db.execute(f"SELECT {self.FIELDS} FROM spans {where}", values).fetchall()
        return [SavedSpan(**{**dict(row), "attributes": json.loads(row["attributes"])}) for row in rows]
