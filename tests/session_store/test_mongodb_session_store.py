"""MongoDBSessionStore: the same contract as LocalSessionStore, in MongoDB.

Most tests use an in-memory stand-in for the collection; the last one runs
against a real MongoDB when MONGODB_URI is set.
"""

from __future__ import annotations

import asyncio
import copy
import os
import uuid
from types import SimpleNamespace

import pytest

from max_ai.capabilities.session_store import MongoDBSessionStore
from max_ai.core.messages import AssistantMessage, ToolCall

from .test_local_session_store import blocked, compacted, compacted_in_its_turn, conversation, grown


class FakeCollection:
    """Enough of PyMongo's async collection for the store."""

    def __init__(self):
        self.docs: list[dict] = []

    @staticmethod
    def _fits(value, wanted) -> bool:
        # A range ({"$gte": 3, "$lt": 5}) or the value itself.
        if not isinstance(wanted, dict):
            return value == wanted
        return value is not None and wanted.get("$gte", value) <= value < wanted.get("$lt", value + 1)

    def _match(self, query):
        return [d for d in self.docs if all(self._fits(d.get(k), v) for k, v in query.items())]

    @staticmethod
    def _project(doc, projection):
        return {k: copy.deepcopy(v) for k, v in doc.items() if projection.get(k)}

    async def find_one(self, query, projection):
        found = self._match(query)
        return self._project(found[0], projection) if found else None

    async def replace_one(self, query, doc, upsert):
        for old in self._match(query):
            self.docs.remove(old)
        self.docs.append(copy.deepcopy(doc))

    def find(self, query, projection):
        return FakeCursor([self._project(doc, projection | {"seq": 1}) for doc in self._match(query)])

    async def bulk_write(self, requests):
        # Each is a pymongo ReplaceOne with upsert: the document takes its place.
        for request in requests:
            await self.replace_one(request._filter, request._doc, upsert=True)

    async def delete_many(self, query):
        for old in self._match(query):
            self.docs.remove(old)

    async def delete_one(self, query):
        found = self._match(query)
        if found:
            self.docs.remove(found[0])
        return SimpleNamespace(deleted_count=len(found[:1]))


class FakeCursor:
    def __init__(self, docs):
        self.docs = docs

    def sort(self, field, direction):
        self.docs.sort(key=lambda doc: doc[field], reverse=direction < 0)
        return self

    async def __aiter__(self):
        for doc in self.docs:
            yield doc


def connected_store() -> tuple[MongoDBSessionStore, FakeCollection]:
    store, collection = MongoDBSessionStore(), FakeCollection()
    store._collection, store._messages, store._connected = collection, FakeCollection(), True
    return store, collection


async def test_round_trip_keeps_the_whole_conversation():
    store, collection = connected_store()
    ctx = conversation()
    info = await store.save(ctx)
    assert (info.title, info.message_count, info.compactions) == ("arma un scraper", 3, 2)
    loaded = await store.load("alice", "s1")
    assert loaded.model_dump(exclude={"run_id"}) == ctx.model_dump(exclude={"run_id"})
    # "$ref"-style keys stay safe: the state and each message go as JSON strings.
    assert isinstance(collection.docs[0]["state"], str)
    assert all(isinstance(doc["message"], str) for doc in store._messages.docs)


async def test_saving_again_adds_only_the_new_messages_and_users_are_isolated():
    store, collection = connected_store()
    ctx = conversation("alice", "s1")
    await store.save(ctx)
    first = [id(doc) for doc in store._messages.docs]
    await store.save(grown(ctx))
    await store.save(conversation("bob", "s1", first="otra cosa"))
    # The three documents of the first save are the same ones, not written again.
    assert [id(doc) for doc in store._messages.docs][:3] == first
    assert len(collection.docs) == 2 and len(store._messages.docs) == 8
    assert [m.text() for m in (await store.load("alice", "s1")).messages][-2:] == ["y ahora", "hecho"]
    assert (await store.load("bob", "s1")).messages[1].text() == "otra cosa"
    assert await store.load("alice", "nope") is None


async def test_a_compaction_moves_the_window_and_the_old_messages_stay():
    store, _ = connected_store()
    ctx = grown(conversation())
    await store.save(ctx)
    info = await store.save(compacted(ctx))
    loaded = await store.load("alice", "s1")
    assert loaded.window_from == 3 and [m.text() for m in loaded.messages] == ["y ahora", "hecho (edited)"]
    assert info.message_count == 5
    whole = await store.history("alice", "s1")
    assert [m.text() for m in whole][1:] == ["arma un scraper", "listo", "y ahora", "hecho (edited)"]


async def test_messages_a_compaction_took_out_before_any_save_are_kept():
    store, _ = connected_store()
    ctx = conversation()
    await store.save(ctx)
    ctx, removed = compacted_in_its_turn(ctx)
    info = await store.save(ctx, removed)
    whole = [m.text() for m in await store.history("alice", "s1")]
    assert info.message_count == 7
    assert whole[1:] == ["arma un scraper", "listo", "paso 0", "paso 1", "paso 2", "paso 3"]
    assert [m.text() for m in (await store.load("alice", "s1")).messages] == ["paso 2", "paso 3"]


async def test_a_compaction_save_that_is_cut_leaves_the_conversation_as_it_was():
    store, collection = connected_store()
    ctx = grown(conversation())
    await store.save(ctx)

    async def broken(query, doc, upsert):
        raise OSError("connection lost")

    # The messages were written, the state was not: the old state still reads five.
    collection.replace_one = broken
    with pytest.raises(OSError):
        await store.save(compacted(ctx))
    loaded = await store.load("alice", "s1")
    assert loaded.window_from == 0 and len(loaded.messages) == 5


async def test_messages_of_a_save_that_was_cut_are_not_read():
    store, _ = connected_store()
    ctx = conversation()
    await store.save(ctx)
    # A save wrote its messages and died before the state.
    store._messages.docs.append({"user_id": "alice", "session_id": "s1", "seq": 3, "message": "{}"})
    assert len((await store.load("alice", "s1")).messages) == 3
    # The next save takes its place.
    await store.save(grown(ctx))
    assert [m.text() for m in await store.history("alice", "s1")][-2:] == ["y ahora", "hecho"]


async def test_a_document_under_the_wrong_key_is_refused():
    store, collection = connected_store()
    await store.save(conversation("alice", "s1"))
    collection.docs[0]["user_id"] = "bob"  # tampered row
    with pytest.raises(ValueError, match="does not belong"):
        await store.load("bob", "s1")


async def test_list_is_newest_first_and_delete():
    store, _ = connected_store()
    for n in range(3):
        await store.save(conversation(session=f"s{n}", first=f"tarea {n}"))
    assert [s.session_id for s in await store.list_sessions("alice")] == ["s2", "s1", "s0"]
    assert len(await store.list_sessions("alice", limit=2)) == 2
    assert await store.delete("alice", "s1") is True
    assert await store.delete("alice", "s1") is False
    assert [s.session_id for s in await store.list_sessions("alice")] == ["s2", "s0"]
    assert {doc["session_id"] for doc in store._messages.docs} == {"s0", "s2"}


async def test_unsafe_ids_never_reach_the_database():
    store, collection = connected_store()
    with pytest.raises(ValueError, match="Invalid"):
        await store.load("alice", {"$ne": None})  # query injection attempt
    assert collection.docs == []


def test_config_stores_the_env_var_name_never_the_uri(monkeypatch):
    monkeypatch.setenv("MY_MONGO", "mongodb://user:secret@host/")
    store = MongoDBSessionStore(collection="chats", uri_env="MY_MONGO")
    stored = store.serialize().model_dump_json()
    assert "secret" not in stored
    back = MongoDBSessionStore.deserialize(stored)
    assert (back.config.collection, back.config.uri_env) == ("chats", "MY_MONGO")


async def test_missing_uri_is_reported(monkeypatch):
    monkeypatch.delenv("MONGODB_URI", raising=False)
    with pytest.raises(ValueError, match="MONGODB_URI"):
        await MongoDBSessionStore().load("alice", "s1")


@pytest.mark.skipif(not os.getenv("MONGODB_URI"), reason="needs MONGODB_URI")
async def test_against_a_real_mongodb():
    collection = f"sessions_test_{uuid.uuid4().hex[:8]}"
    ctx = conversation()
    ctx.messages.append(AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="t1", tool_name="schema", parameters={"$ref": "#/defs/x", "a.b": 1})]))
    first, second = MongoDBSessionStore(collection=collection), MongoDBSessionStore(collection=collection)
    async with first, second:  # two processes sharing one database
        try:
            await first.save(ctx)
            loaded = await second.load("alice", "s1")
            assert loaded.model_dump(exclude={"run_id"}) == ctx.model_dump(exclude={"run_id"})
            await first.save(compacted(grown(ctx)))
            assert [m.text() for m in (await second.load("alice", "s1")).messages] == ["y ahora", "hecho (edited)"]
            assert len(await second.history("alice", "s1")) == 6
            assert [s.session_id for s in await second.list_sessions("alice")] == ["s1"]
            assert await second.delete("alice", "s1") is True
        finally:
            await first._collection.drop()
            await first._messages.drop()


async def test_a_message_taken_out_after_it_was_saved_does_not_come_back():
    store, _ = connected_store()
    ctx = grown(conversation())
    await store.save(ctx)
    info = await store.save(blocked(ctx))
    said = ["max iterations reached", "[removed]", "blocked"]
    assert info.message_count == 3
    assert [m.text() for m in (await store.load("alice", "s1")).messages] == said
    assert [m.text() for m in await store.history("alice", "s1")] == said
    # The conversation goes on after it.
    await store.save(grown(ctx))
    assert [m.text() for m in (await store.load("alice", "s1")).messages] == [*said, "y ahora", "hecho"]


class Cut(Exception):
    """The connection is lost."""


@pytest.mark.parametrize("change", [blocked, compacted, grown])
async def test_a_save_cut_at_any_moment_leaves_a_whole_conversation(change):
    def texts(ctx) -> list[str]:
        return [m.text() for m in ctx.messages]

    async def saved_and_cut(writes: int):
        """The store after a save that lost its connection when ``writes`` were done."""
        store, _ = connected_store()
        ctx = grown(conversation())
        await store.save(ctx)
        before, left = texts(ctx), [writes]
        for collection in (store._collection, store._messages):
            for name in ("replace_one", "bulk_write", "delete_many"):
                def cut(real=getattr(collection, name)):
                    async def write(*args, **kwargs):
                        if left[0] == 0:
                            raise Cut
                        left[0] -= 1
                        return await real(*args, **kwargs)
                    return write
                setattr(collection, name, cut())
        ctx = change(ctx)
        done = True
        try:
            await store.save(ctx)
        except Cut:
            done = False
        left[0] = -1  # it is back
        return store, ctx, before, done

    for writes in range(20):
        store, ctx, before, done = await saved_and_cut(writes)
        assert texts(await store.load("alice", "s1")) in (before, texts(ctx)), writes
        # The next save finishes what was cut, and goes on.
        await store.save(grown(ctx))
        assert texts(await store.load("alice", "s1")) == texts(ctx), writes
        assert len(await store.history("alice", "s1")) == ctx.window_from + len(ctx.messages)
        # A session is small whatever its messages weigh: MongoDB takes 16 MB in a document.
        assert all("hecho" not in str(doc) for doc in store._collection.docs)
    assert done  # the last ones were not cut: every write was tried


@pytest.mark.parametrize("change", [blocked, compacted, grown])
async def test_a_conversation_read_during_a_save_is_whole(change):
    store, _ = connected_store()
    ctx = grown(conversation())
    await store.save(ctx)
    seen = [[m.text() for m in ctx.messages]]

    # A save goes one step on at each thing the reader or the save itself asks.
    for collection in (store._collection, store._messages):
        for name in ("find_one", "replace_one", "bulk_write", "delete_many"):
            def slow(real=getattr(collection, name)):
                async def step(*args, **kwargs):
                    await asyncio.sleep(0)
                    return await real(*args, **kwargs)
                return step
            setattr(collection, name, slow())

    ctx = change(ctx)
    seen.append([m.text() for m in ctx.messages])
    for start in range(16):
        saving = asyncio.create_task(store.save(ctx))
        for _ in range(start):
            await asyncio.sleep(0)
        assert [m.text() for m in (await store.load("alice", "s1")).messages] in seen, start
        await saving
        ctx = change(ctx) if change is grown else ctx
        seen.append([m.text() for m in ctx.messages])
