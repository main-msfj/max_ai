"""The CLI keeps the conversations in a SQLite file of the agent when the host gives no store."""

from __future__ import annotations

from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.cli import app as cli
from max_ai.cli.app import MaxAIApp, run_cli
from tests.cli.test_sessions import make_agent


async def test_without_a_store_the_conversations_go_to_a_file_of_the_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.setting, "max_ai_home", tmp_path / "home")
    seen: list[MaxAIApp] = []

    async def run_async(self: MaxAIApp) -> None:
        seen.append(self)

    monkeypatch.setattr(MaxAIApp, "run_async", run_async)
    (tmp_path / "work").mkdir()
    # 1. No store: one of SQLite, in the user's folder, named after the agent; /activity has its file.
    async with make_agent(tmp_path) as agent:
        await run_cli(agent, user_id="marvin")
        store = seen[0].store
        assert isinstance(store, SQLiteSessionStore)
        assert store.path == tmp_path / "home" / "sessions" / f"{agent.name}.db"
        assert seen[0]._activity is not None
    # 2. A store given by the host is the one used.
    async with make_agent(tmp_path) as agent:
        given = SQLiteSessionStore(tmp_path / "mine.db")
        await run_cli(agent, user_id="marvin", store=given)
        assert seen[1].store is given


def test_the_name_of_the_file_has_only_plain_characters(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.setting, "max_ai_home", tmp_path)
    assert MaxAIApp.sessions_file("my agent/../x").name == "my_agent_.._x.db"
    assert MaxAIApp.sessions_file("../").name == "agent.db"
