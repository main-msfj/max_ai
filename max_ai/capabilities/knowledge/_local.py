"""The knowledge in one SQLite file: the one for development."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import typing as t
from pathlib import Path

from pydantic import BaseModel

from ...base.embedding import CoreEmbedding
from ...base.knowledge import CoreKnowledge, SearchType
from ...core.blocks import KnowledgeBlock
from ...core.embeddings import pack_vector, unpack_vector


class LocalKnowledgeConfig(BaseModel):
    """What is stored of a ``LocalKnowledge``: where its file is and how it searches."""

    name: str
    description: str
    path: str
    search_type: SearchType = "hybrid"
    top_k: int = 5
    max_tokens: int = 2_000
    min_score: float = 0.35
    embedding: dict[str, t.Any] | None = None  # a serialized CoreEmbedding


class LocalKnowledge(CoreKnowledge):
    """Every block of every source in one SQLite file. A search reads all the
    rows of its source and ranks them in memory: fine for development, not
    for tens of thousands of blocks."""

    component_schema = LocalKnowledgeConfig
    component_provider_override = "max_ai.capabilities.knowledge.LocalKnowledge"

    SCHEMA: t.ClassVar[str] = (
        "CREATE TABLE IF NOT EXISTS knowledge ("
        "source TEXT NOT NULL, id TEXT NOT NULL, content TEXT NOT NULL, tokens INTEGER NOT NULL, "
        "metadata TEXT NOT NULL, vector BLOB, model TEXT, PRIMARY KEY (source, id))"
    )

    def __init__(self, name: str, description: str, path: str | Path, **how: t.Any) -> None:
        super().__init__(name, description, **how)
        self.path = Path(path)
        self._db: sqlite3.Connection | None = None
        self._lock = threading.Lock()  # one statement at a time on the connection

    def _to_config(self) -> LocalKnowledgeConfig:
        embedding = self.embedding.serialize().model_dump(exclude_none=True) if self.embedding else None
        return LocalKnowledgeConfig(
            name=self.name, description=self.description, path=str(self.path),
            search_type=self.search_type, top_k=self.top_k, max_tokens=self.max_tokens,
            min_score=self.min_score, embedding=embedding,
        )

    @classmethod
    def _from_config(cls, config: LocalKnowledgeConfig) -> t.Self:  # type: ignore[override]
        embedding = CoreEmbedding.deserialize(config.embedding) if config.embedding else None
        return cls(**config.model_dump(exclude={"embedding"}), embedding=embedding)

    # -------- CONNECTION ------------------------------------------------------------------
    async def connect(self) -> None:
        def open_file() -> sqlite3.Connection:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, check_same_thread=False)
            db.execute(self.SCHEMA)
            return db

        self._db = await asyncio.to_thread(open_file)

    async def disconnect(self) -> None:
        db, self._db = self._db, None
        self._connected = False  # the next call opens the file again
        if db is not None:
            await asyncio.to_thread(db.close)

    async def _run(self, work: t.Callable[[sqlite3.Connection], t.Any]) -> t.Any:
        """``work`` in a thread, alone on the connection, inside one transaction."""
        db = self._db
        assert db is not None

        def alone() -> t.Any:
            with self._lock, db:
                return work(db)

        return await asyncio.to_thread(alone)

    # -------- BACKEND HOOKS ---------------------------------------------------------------
    async def _stored(self) -> list[KnowledgeBlock]:
        rows = await self._run(lambda db: db.execute(
            "SELECT id, content, tokens, metadata, vector, model FROM knowledge WHERE source=? ORDER BY rowid",
            (self.name,),
        ).fetchall())
        return [
            KnowledgeBlock(
                id=id, content=content, tokens=tokens, metadata=json.loads(metadata),
                vector=unpack_vector(vector) if vector is not None else None, model=model,
            )
            for id, content, tokens, metadata, vector, model in rows
        ]

    async def _put(self, block: KnowledgeBlock) -> None:
        vector = pack_vector(block.vector) if block.vector is not None else None
        await self._run(lambda db: db.execute(
            "INSERT OR REPLACE INTO knowledge VALUES (?, ?, ?, ?, ?, ?, ?)",
            (self.name, block.id, block.content, block.tokens,
             json.dumps(block.metadata, ensure_ascii=False), vector, block.model),
        ))

    async def _remove(self, id: str) -> bool:
        deleted = await self._run(lambda db: db.execute(
            "DELETE FROM knowledge WHERE source=? AND id=?", (self.name, id),
        ).rowcount)
        return deleted > 0
