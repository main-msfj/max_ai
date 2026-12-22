"""Sessions in MongoDB: one document per conversation and one per message."""

from __future__ import annotations

import asyncio
import json
import os
import typing as t
from itertools import count

from ....base.session_store import CoreSessionStore
from ....core.messages import CoreMessage, Message
from ....core.model.session import SessionInfo
from ....types.run_context import RunContext
from ._model import MongoDBSessionStoreConfig

# Listing reads only these fields, never the whole conversation.
_INFO_FIELDS = {"_id": 0, "user_id": 1, "session_id": 1, "title": 1,
                "updated_at": 1, "message_count": 1, "compactions": 1}


class MongoDBSessionStore(CoreSessionStore):
    """Any number of processes or serverless invocations can save and resume
    the same user's sessions. The messages are documents of their own
    (collection ``<collection>_messages``) that are only added: a compaction
    moves the window (``window_from``) and the old ones stay. The session's
    document holds the listing fields and the rest of the ``RunContext``,
    small and written whole. Both go as JSON strings (tool arguments and
    schemas may use keys such as ``$ref`` that MongoDB won't store as field
    names). PyMongo is an optional dependency.
    """

    NOT_STATE: t.ClassVar[set[str]] = {"messages", "run_id", "source_id", "context"}  # documents of their own, or of one run

    # Of a session: how many messages it has; and, of a save that was changing some,
    # how many and from where. Those wait in places of their own: -1, -2, -3...
    PLACES: t.ClassVar[dict[str, int]] = {"message_count": 1, "changing": 1, "changing_from": 1}

    READS: t.ClassVar[int] = 10  # times a session that is being saved is read before giving up

    component_schema = MongoDBSessionStoreConfig
    component_provider_override = "max_ai.capabilities.session_store.mongodb.MongoDBSessionStore"

    def __init__(
        self,
        database: str = "max_ai",
        collection: str = "sessions",
        uri_env: str = "MONGODB_URI",
        server_selection_timeout_ms: int = 5000,
    ) -> None:
        super().__init__()
        self.config = MongoDBSessionStoreConfig(
            database=database, collection=collection, uri_env=uri_env,
            server_selection_timeout_ms=server_selection_timeout_ms,
        )
        self._mongo_lock = asyncio.Lock()
        self._mongo_client: t.Any = None
        self._collection: t.Any = None
        self._messages: t.Any = None

    def _to_config(self) -> MongoDBSessionStoreConfig:
        return self.config.model_copy()

    @classmethod
    def _from_config(cls, config: MongoDBSessionStoreConfig) -> MongoDBSessionStore:
        return cls(**config.model_dump())

    # -------- CONNECTION -----------------------------------------------------------
    async def connect(self) -> None:
        async with self._mongo_lock:
            if self._mongo_client is not None:
                return
            try:
                from pymongo import AsyncMongoClient
            except ImportError as error:
                raise ImportError("Install MongoDB support with: pip install 'maxai[mongodb]'") from error
            uri = os.environ.get(self.config.uri_env)
            if not uri or not uri.strip():
                raise ValueError(f"Set {self.config.uri_env} to your MongoDB connection URI")
            client = AsyncMongoClient(
                uri, tz_aware=True, serverSelectionTimeoutMS=self.config.server_selection_timeout_ms,
            )
            try:
                await client.admin.command("ping")
                collection = client[self.config.database][self.config.collection]
                await collection.create_index(
                    [("user_id", 1), ("session_id", 1)], unique=True, name="session_identity",
                )
                await collection.create_index(
                    [("user_id", 1), ("updated_at", -1)], name="session_recent",
                )
                messages = client[self.config.database][f"{self.config.collection}_messages"]
                await messages.create_index(
                    [("user_id", 1), ("session_id", 1), ("seq", 1)], unique=True, name="message_place",
                )
            except BaseException:
                await client.close()
                raise
            self._mongo_client, self._collection, self._messages = client, collection, messages

    async def disconnect(self) -> None:
        async with self._mongo_lock:
            client, self._mongo_client = self._mongo_client, None
            self._collection = self._messages = None
            if client is not None:
                await client.close()

    # -------- BACKEND HOOKS -----------------------------------------------------------
    async def _read(self, key: dict[str, str], start: int, doc: dict[str, t.Any]) -> list[Message]:
        """The messages of the conversation from ``start`` on, in order; ``doc`` is its session."""
        return [
            t.cast("Message", CoreMessage.parse_msg(json.loads(message)))
            for message in await self._raw(key, start, doc)
        ]

    async def _raw(self, key: dict[str, str], start: int, doc: dict[str, t.Any]) -> list[str]:
        """The same messages as they are stored."""
        if doc.get("changing") is None:
            return await self._between(key, start, doc["message_count"])
        # A save was cut while it changed the last ones: those are the ones that wait.
        end = doc["changing_from"]
        return [*await self._between(key, start, end), *(await self._waiting(key, doc))[max(0, start - end):]]

    async def _between(self, key: dict[str, str], start: int, end: int) -> list[str]:
        """What is stored from the place ``start`` to before ``end``, in order."""
        cursor = self._messages.find(
            {**key, "seq": {"$gte": start, "$lt": end}}, {"_id": 0, "message": 1}
        ).sort("seq", 1)
        return [stored["message"] async for stored in cursor]

    async def _waiting(self, key: dict[str, str], doc: dict[str, t.Any]) -> list[str]:
        """The messages a save that was cut left waiting for their places."""
        return (await self._between(key, -doc["changing"], 0))[::-1]

    async def _put(self, key: dict[str, str], start: int, messages: t.Sequence[str], step: int = 1) -> None:
        """Write ``messages`` in their places from ``start``. None is deleted first."""
        from pymongo import ReplaceOne

        if messages:
            await self._messages.bulk_write([
                ReplaceOne({**key, "seq": seq}, {**key, "seq": seq, "message": message}, upsert=True)
                for seq, message in zip(count(start, step), messages)
            ])

    async def _whole(
        self, key: dict[str, str], whole: bool = False
    ) -> tuple[dict[str, t.Any], list[Message]] | None:
        """The session and its messages, those of its window or, with ``whole``, all. Read
        again when a save changed it meanwhile: half of each would be neither."""
        fields = {"_id": 0, "state": 1, "window_from": 1, "updated_at": 1, **self.PLACES}
        doc = await self._collection.find_one(key, fields)
        for _ in range(self.READS):
            if doc is None:
                return None
            messages = await self._read(key, 0 if whole else doc["window_from"], doc)
            before, doc = doc, await self._collection.find_one(key, fields)
            if doc == before:
                return before, messages
        raise RuntimeError(f"Session {key['session_id']!r} is being saved again and again; try later")

    async def _load(self, user_id: str, session_id: str) -> RunContext | None:
        found = await self._whole({"user_id": user_id, "session_id": session_id})
        if found is None:
            return None
        ctx = RunContext.model_validate_json(found[0]["state"])
        ctx.messages = found[1]
        return ctx

    async def _history(self, user_id: str, session_id: str) -> list[Message]:
        found = await self._whole({"user_id": user_id, "session_id": session_id}, whole=True)
        return found[1] if found is not None else []

    async def _save(self, ctx: RunContext, info: SessionInfo, removed: t.Sequence[Message]) -> None:
        key = {"user_id": info.user_id, "session_id": info.session_id}
        # 1. At the last save: where the window began, and how many messages there were.
        was = await self._collection.find_one(key, {"_id": 0, "window_from": 1, **self.PLACES})
        saved_count = was["message_count"] if was is not None else 0
        #    One that was cut while it changed messages is finished first: the places
        #    where those wait are needed again.
        if was is not None and was.get("changing") is not None:
            await self._put(key, was["changing_from"], await self._waiting(key, was))
            kept = await self._collection.find_one(key, {**_INFO_FIELDS, "window_from": 1, "state": 1})
            await self._collection.replace_one(key, kept, upsert=True)
            was = {"window_from": was["window_from"], "message_count": saved_count}
        # 2. Only the messages that are new or changed are written. A compaction moved the window: the few
        #    it kept are written again (a provider's signed thinking left them), after
        #    the ones it took out before they were ever saved.
        first = ctx.window_from
        if was is not None and was["window_from"] == ctx.window_from:
            first += self.unchanged(await self._raw(key, first, was), ctx.messages)
        lost = self.unsaved(ctx, removed, saved_count)
        start = first - len(lost)
        new = [message.model_dump_json() for message in [*lost, *ctx.messages[first - ctx.window_from :]]]
        session = {
            **info.model_dump(), "window_from": ctx.window_from,
            "state": ctx.model_dump_json(exclude=self.NOT_STATE),
        }
        # 3. Some that were saved change: they are written apart, and then the session
        #    says so in one write. A save cut before or after it leaves a whole conversation.
        if start < saved_count:
            await self._put(key, -1, new, step=-1)
            await self._collection.replace_one(
                key, {**session, "changing": len(new), "changing_from": start}, upsert=True,
            )
        # 4. Each message in its place, then the state, whole: from here they are the conversation.
        await self._put(key, start, new)
        await self._collection.replace_one(key, session, upsert=True)
        # 5. Past the count: taken out, or of an earlier save that was cut. Nobody reads them.
        await self._messages.delete_many({**key, "seq": {"$gte": info.message_count}})
        if start < saved_count:
            await self._messages.delete_many({**key, "seq": {"$lt": 0}})

    async def _list(self, user_id: str) -> t.Iterable[SessionInfo]:
        cursor = self._collection.find({"user_id": user_id}, _INFO_FIELDS)
        return [SessionInfo.model_validate(doc) async for doc in cursor]

    async def _delete(self, user_id: str, session_id: str) -> bool:
        key = {"user_id": user_id, "session_id": session_id}
        # The session first: messages left without one are read by nobody.
        result = await self._collection.delete_one(key)
        await self._messages.delete_many(key)
        return result.deleted_count > 0
