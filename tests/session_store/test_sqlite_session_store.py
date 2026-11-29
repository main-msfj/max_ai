"""SQLiteSessionStore: every session in one database file."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from max_ai.capabilities.session_store import SQLiteSessionStore
from max_ai.types.run_context import RunContext
from tests.session_store.test_local_session_store import conversation


async def test_round_trip_keeps_the_whole_conversation(tmp_path):
    # The folder of the file is made when it is missing.
    path = tmp_path / "data" / "sessions.db"
    store = SQLiteSessionStore(path)
    ctx = conversation()
    info = await store.save(ctx)
    assert (info.title, info.message_count, info.compactions) == ("arma un scraper", 3, 2)
    await store.disconnect()

    loaded = await SQLiteSessionStore(path).load("alice", "s1")  # e.g. another process
    assert loaded.model_dump() == ctx.model_dump()
    assert loaded.plan.steps[0].status == "active"
    assert await SQLiteSessionStore(path).load("alice", "nope") is None


async def test_saving_again_replaces_the_row(tmp_path):
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    await store.save(conversation(first="primero"))
    await store.save(conversation(first="segundo"))
    (only,) = await store.list_sessions("alice")
    assert only.title == "segundo" and only.updated_at.tzinfo is not None
    assert (await store.load("alice", "s1")).messages[1].text() == "segundo"


async def test_users_never_see_each_other(tmp_path):
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path)
    await store.save(conversation("alice", "s1"))
    await store.save(conversation("bob", "s1", first="otra cosa"))
    assert [s.title for s in await store.list_sessions("alice")] == ["arma un scraper"]
    assert (await store.load("bob", "s1")).messages[1].text() == "otra cosa"

    # A row put under someone else's name is refused, not served.
    with sqlite3.connect(path) as db:
        db.execute(
            "INSERT INTO sessions SELECT 'bob', 's2', title, updated_at, message_count, "
            "compactions, context FROM sessions WHERE user_id = 'alice'"
        )
    with pytest.raises(ValueError, match="does not belong"):
        await store.load("bob", "s2")


@pytest.mark.parametrize("bad", ["../etc", "a/b", "", "x" * 129, "sp ace"])
async def test_unsafe_ids_are_rejected(tmp_path, bad):
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    with pytest.raises(ValueError, match="Invalid"):
        await store.load(bad, "s1")
    with pytest.raises(ValueError, match="Invalid"):
        await store.save(RunContext(user_id="alice", session_id=bad))


async def test_what_a_user_wrote_is_never_run_as_sql(tmp_path):
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    nasty = "'); DROP TABLE sessions; --"
    await store.save(conversation(first=nasty))
    assert [s.title for s in await store.list_sessions("alice")] == [nasty]


async def test_list_is_newest_first_with_a_limit(tmp_path):
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    for n in range(3):
        await store.save(conversation(session=f"s{n}", first=f"tarea {n}"))
    listed = await store.list_sessions("alice")
    assert [s.session_id for s in listed] == ["s2", "s1", "s0"]
    assert len(await store.list_sessions("alice", limit=2)) == 2
    assert await store.list_sessions("nobody") == []


async def test_delete(tmp_path):
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    await store.save(conversation())
    assert await store.delete("alice", "s1") is True
    assert await store.delete("alice", "s1") is False
    assert await store.load("alice", "s1") is None and await store.list_sessions("alice") == []


async def test_a_closed_store_opens_again_when_it_is_used(tmp_path):
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    await store.save(conversation())
    await store.disconnect()
    assert (await store.load("alice", "s1")) is not None


def test_store_is_a_serializable_component(tmp_path):
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    component = store.serialize()
    assert component.provider == "max_ai.capabilities.session_store.sqlite.SQLiteSessionStore"
    assert component.config == {"path": str(tmp_path / "sessions.db")}
    assert SQLiteSessionStore.deserialize(component).path == Path(tmp_path / "sessions.db")
