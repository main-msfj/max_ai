"""SQLiteSessionStore: every session in one database file."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from max_ai.capabilities.session_store import SQLiteSessionStore
from max_ai.types.run_context import RunContext
from tests.session_store.test_local_session_store import (
    blocked,
    compacted,
    compacted_in_its_turn,
    conversation,
    grown,
)


async def test_round_trip_keeps_the_whole_conversation(tmp_path):
    # The folder of the file is made when it is missing.
    path = tmp_path / "data" / "sessions.db"
    store = SQLiteSessionStore(path)
    ctx = conversation()
    info = await store.save(ctx)
    assert (info.title, info.message_count, info.compactions) == ("arma un scraper", 3, 2)
    await store.disconnect()

    loaded = await SQLiteSessionStore(path).load("alice", "s1")  # e.g. another process
    # All but what is of one run only: its id and the window it measured.
    assert loaded.model_dump(exclude={"run_id"}) == ctx.model_dump(exclude={"run_id"})
    assert loaded.plan.steps[0].status == "active"
    assert await SQLiteSessionStore(path).load("alice", "nope") is None


def rows(path) -> list[int]:
    """The place of each message row."""
    with sqlite3.connect(path) as db:
        return [seq for (seq,) in db.execute("SELECT seq FROM messages ORDER BY seq")]


def written(path) -> list[tuple[str, int]]:
    """Every row added to or taken from ``messages`` since the first call, in
    order. A rowid cannot tell: SQLite gives a deleted one again."""
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS seen (what TEXT, seq INTEGER);
            CREATE TRIGGER IF NOT EXISTS added AFTER INSERT ON messages
                BEGIN INSERT INTO seen VALUES ('added', new.seq); END;
            CREATE TRIGGER IF NOT EXISTS taken AFTER DELETE ON messages
                BEGIN INSERT INTO seen VALUES ('taken', old.seq); END;
        """)
        return db.execute("SELECT what, seq FROM seen ORDER BY rowid").fetchall()


async def test_saving_again_adds_only_the_new_messages(tmp_path):
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path)
    ctx = conversation()
    await store.save(ctx)
    assert written(path) == []
    info = await store.save(grown(ctx))
    # The three rows of the first save are not touched: only the two new ones are added.
    assert written(path) == [("added", 3), ("added", 4)] and rows(path) == [0, 1, 2, 3, 4]
    assert info.message_count == 5 and info.updated_at.tzinfo is not None
    assert [m.text() for m in (await store.load("alice", "s1")).messages][-2:] == ["y ahora", "hecho"]
    assert len(await store.list_sessions("alice")) == 1


async def test_a_compaction_moves_the_window_and_the_old_messages_stay(tmp_path):
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path)
    ctx = grown(conversation())
    await store.save(ctx)
    assert written(path) == []
    info = await store.save(compacted(ctx))
    # 1. The model's window is the two kept, as the compaction left them.
    loaded = await store.load("alice", "s1")
    assert loaded.window_from == 3 and [m.text() for m in loaded.messages] == ["y ahora", "hecho (edited)"]
    # 2. The rows before the window were not touched; the whole conversation is still there.
    assert {seq for _, seq in written(path)} == {3, 4} and info.message_count == 5
    whole = await store.history("alice", "s1")
    assert [m.text() for m in whole][1:] == ["arma un scraper", "listo", "y ahora", "hecho (edited)"]
    # 3. The next turn is added after them.
    await store.save(grown(loaded))
    assert rows(path) == list(range(7))
    assert len((await store.load("alice", "s1")).messages) == 4


async def test_messages_a_compaction_took_out_before_any_save_are_kept(tmp_path):
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path)
    ctx = conversation()
    await store.save(ctx)
    assert written(path) == []
    ctx, removed = compacted_in_its_turn(ctx)
    info = await store.save(ctx, removed)
    # The three saved before are not touched; the two never saved go in their place.
    assert written(path) == [("added", seq) for seq in (3, 4, 5, 6)] and info.message_count == 7
    whole = [m.text() for m in await store.history("alice", "s1")]
    assert whole[1:] == ["arma un scraper", "listo", "paso 0", "paso 1", "paso 2", "paso 3"]
    assert [m.text() for m in (await store.load("alice", "s1")).messages] == ["paso 2", "paso 3"]
    # A conversation compacted in its very first turn, never saved before.
    first, removed = compacted_in_its_turn(conversation(session="s2"))
    await store.save(first, removed)
    assert len(await store.history("alice", "s2")) == 7


async def test_deleting_a_conversation_removes_its_messages(tmp_path):
    path = tmp_path / "sessions.db"
    store = SQLiteSessionStore(path)
    await store.save(conversation())
    await store.save(conversation(session="s2"))
    assert await store.delete("alice", "s1") is True and await store.delete("alice", "s1") is False
    assert len(rows(path)) == 3 and await store.history("alice", "s1") == []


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
            "compactions, state FROM sessions WHERE user_id = 'alice'"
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


async def test_a_message_taken_out_after_it_was_saved_does_not_come_back(tmp_path):
    store = SQLiteSessionStore(tmp_path / "sessions.db")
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
