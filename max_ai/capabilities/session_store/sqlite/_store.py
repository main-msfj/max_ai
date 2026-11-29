"""Session in Sqlite: one document per ``(user_id, session_id)``."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import typing as t
from pathlib import Path

from pydantic import BaseModel

from ....base.session_store import CoreSessionStore
from ....core.model.session import SessionInfo
from ....types.run_context import RunContext
from ._model import SQLiteSessionStoreConfig

# Schema 
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    user_id       TEXT NOT NULL,
    session_id    TEXT NOT NULL,
    title         TEXT NOT NULL,
    updated_at    TEXT NOT NULL,
    message_count INTEGER NOT NULL,
    compactions   INTEGER NOT NULL,
    context       TEXT NOT NULL,
    PRIMARY KEY (user_id, session_id)
);
"""

class SQLiteSessionStore(CoreSessionStore):
    """Every session of every user in one database file. A save is one row
    written in one transaction: the listing fields and the conversation
    never disagree, and a save that is cut leaves the row as it was.
    """

    component_schema = SQLiteSessionStoreConfig
    component_provider_override = "max_ai.capabilities.session_store.sqlite.SQLiteSessionStore"

    PRAGMA: t.ClassVar[str] = "PRAGMA journal_mode=WAL"
    INFO: t.ClassVar[str] = "user_id, session_id, title, updated_at, message_count, compactions"
    
    def __init__(self, path: str | Path) -> None:
        super().__init__()
        self.path = Path(path)
        self._db: sqlite3.Connection | None = None
        self._lock = threading.Lock()


    def _to_config(self) -> SQLiteSessionStoreConfig:
        return SQLiteSessionStoreConfig(path=str(self.path))

    @classmethod
    def _from_config(cls, config: BaseModel) -> SQLiteSessionStore:
        return cls(path=SQLiteSessionStoreConfig.model_validate(config.model_dump()).path)

    async def connect(self) -> None:

        # 1. folder where file is located 
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, check_same_thread=False)
        db.row_factory = sqlite3.Row

        # 2. Reader do not wait 
        db.execute(self.PRAGMA)
        db.executescript(SCHEMA)
        self._db = db 

    async def disconnect(self) -> None:
        db, self._db, self._connected = self._db, None, False 
        if db is not None:
            db.close()

    async def _run(self, sql: str, values: tuple[t.Any, ...] = ()) -> list[sqlite3.Row]:
        """Run one statement off the event loop, one at a time, in its own
        transaction: all of it is written or none."""

        def work() -> list[sqlite3.Row]:
            if self._db is None:
                raise RuntimeError("The Session Store is closed")
            with self._lock, self._db:
                return self._db.execute(sql, values).fetchall()

        return await asyncio.to_thread(work)

    async def _load(self, user_id: str, session_id: str) -> RunContext | None:
        rows = await self._run(
            "SELECT context FROM sessions WHERE user_id = ? AND session_id = ?",
            (user_id, session_id),
        )
        return RunContext.model_validate_json(rows[0]["context"]) if rows else None

    async def _save(self, ctx: RunContext, info: SessionInfo) -> None:
        await self._run(
            f"INSERT OR REPLACE INTO sessions ({self.INFO}, context) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                info.user_id, info.session_id, info.title, info.updated_at.isoformat(),
                info.message_count, info.compactions, ctx.model_dump_json(),
            ),
        )

    async def _list(self, user_id: str) -> t.Iterable[SessionInfo]:
        rows = await self._run(f"SELECT {self.INFO} FROM sessions WHERE user_id = ?", (user_id,))
        return [SessionInfo.model_validate(dict(row)) for row in rows]

    async def _delete(self, user_id: str, session_id: str) -> bool:
        # RETURNING gives back the row that was removed, when there was one.
        rows = await self._run(
            "DELETE FROM sessions WHERE user_id = ? AND session_id = ? RETURNING 1",
            (user_id, session_id),
        )
        return bool(rows)