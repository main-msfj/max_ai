"""Sessions in SQLite: one row per conversation and one row per message."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import typing as t
from pathlib import Path

from pydantic import BaseModel

from ....base.session_store import CoreSessionStore
from ....core.messages import CoreMessage, Message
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
    state         TEXT NOT NULL,      -- the RunContext without its messages
    PRIMARY KEY (user_id, session_id)
);
CREATE TABLE IF NOT EXISTS messages (
    user_id    TEXT NOT NULL,
    session_id TEXT NOT NULL,
    seq        INTEGER NOT NULL,      -- place in the whole conversation, from 0
    message    TEXT NOT NULL,
    PRIMARY KEY (user_id, session_id, seq)
);
"""

T = t.TypeVar("T")

class SQLiteSessionStore(CoreSessionStore):
    """Every session of every user in one database file. The messages are
    rows that are only added: a compaction moves the window (``window_from``)
    and the old ones stay. The rest of the ``RunContext`` is small and is
    written whole. A save is one transaction: all of it is written or none.
    """

    component_schema = SQLiteSessionStoreConfig
    component_provider_override = "max_ai.capabilities.session_store.sqlite.SQLiteSessionStore"

    PRAGMA: t.ClassVar[str] = "PRAGMA journal_mode=WAL"
    INFO: t.ClassVar[str] = "user_id, session_id, title, updated_at, message_count, compactions"
    OF: t.ClassVar[str] = "WHERE user_id = ? AND session_id = ?"
    NOT_STATE: t.ClassVar[set[str]] = {"messages", "run_id", "source_id", "context"}  # rows of their own, or of one run
    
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

    async def _do(self, work: t.Callable[[sqlite3.Connection], T]) -> T:
        """Run ``work`` off the event loop, one at a time, in one transaction:
        all of it is written or none."""

        def locked() -> T:
            if self._db is None:
                raise RuntimeError("The Session Store is closed")
            with self._lock, self._db:
                return work(self._db)

        return await asyncio.to_thread(locked)

    async def _run(self, sql: str, values: tuple[t.Any, ...] = ()) -> list[sqlite3.Row]:
        """One statement, in its own transaction."""
        return await self._do(lambda db: db.execute(sql, values).fetchall())

    @staticmethod
    def _read(rows: t.Iterable[sqlite3.Row]) -> list[Message]:
        return [t.cast("Message", CoreMessage.parse_msg(json.loads(row["message"]))) for row in rows]

    async def _load(self, user_id: str, session_id: str) -> RunContext | None:
        key = (user_id, session_id)

        def work(db: sqlite3.Connection) -> RunContext | None:
            db.execute("BEGIN")  # one snapshot for the state and its messages
            # 1. The state.
            row = db.execute(f"SELECT state FROM sessions {self.OF}", key).fetchone()
            if row is None:
                return None
            ctx = RunContext.model_validate_json(row["state"])
            # 2. The messages of its window, in order.
            rows = db.execute(
                f"SELECT message FROM messages {self.OF} AND seq >= ? ORDER BY seq",
                (*key, ctx.window_from),
            )
            ctx.messages = self._read(rows)
            return ctx

        return await self._do(work)

    async def _history(self, user_id: str, session_id: str) -> list[Message]:
        rows = await self._run(f"SELECT message FROM messages {self.OF} ORDER BY seq", (user_id, session_id))
        return self._read(rows)

    async def _save(self, ctx: RunContext, info: SessionInfo, removed: t.Sequence[Message]) -> None:
        key = (info.user_id, info.session_id)
        state = ctx.model_dump_json(exclude=self.NOT_STATE)

        def work(db: sqlite3.Connection) -> None:
            # 1. At the last save: where the window began, and how many messages there were.
            was = db.execute(
                f"SELECT json_extract(state, '$.window_from'), message_count FROM sessions {self.OF}", key
            ).fetchone()
            count = was[1] if was is not None else 0
            # 2. Only the messages that are new or changed are written. A compaction moved the window: the few
            #    it kept are written again (a provider's signed thinking left them), after
            #    the ones it took out before they were ever saved.
            first = ctx.window_from
            if was is not None and was[0] == ctx.window_from:
                saved = db.execute(f"SELECT message FROM messages {self.OF} AND seq >= ? ORDER BY seq", (*key, first))
                first += self.unchanged([row["message"] for row in saved], ctx.messages)
            lost = self.unsaved(ctx, removed, count)
            start = first - len(lost)
            db.execute(f"DELETE FROM messages {self.OF} AND seq >= ?", (*key, start))
            db.executemany(
                "INSERT INTO messages (user_id, session_id, seq, message) VALUES (?, ?, ?, ?)",
                [
                    (*key, start + n, message.model_dump_json())
                    for n, message in enumerate([*lost, *ctx.messages[first - ctx.window_from :]])
                ],
            )
            # 3. The state, whole: it is small.
            db.execute(
                f"INSERT OR REPLACE INTO sessions ({self.INFO}, state) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    *key, info.title, info.updated_at.isoformat(),
                    info.message_count, info.compactions, state,
                ),
            )

        await self._do(work)

    async def _list(self, user_id: str) -> t.Iterable[SessionInfo]:
        rows = await self._run(f"SELECT {self.INFO} FROM sessions WHERE user_id = ?", (user_id,))
        return [SessionInfo.model_validate(dict(row)) for row in rows]

    async def _delete(self, user_id: str, session_id: str) -> bool:
        key = (user_id, session_id)

        def work(db: sqlite3.Connection) -> bool:
            db.execute(f"DELETE FROM messages {self.OF}", key)
            # RETURNING gives back the row that was removed, when there was one.
            return bool(db.execute(f"DELETE FROM sessions {self.OF} RETURNING 1", key).fetchall())

        return await self._do(work)
