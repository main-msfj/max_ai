"""The CLI keeps the conversations in a SQLite file of the agent when the host gives no store."""

from __future__ import annotations

import os

from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.interface.cli import app as cli
from max_ai.interface.cli.app import MaxAIApp, run_cli
from max_ai.interface.server import AgentServer
from tests.cli.test_sessions import Agent, EchoLLM, LocalSandbox, make_agent


async def test_without_a_store_the_conversations_go_to_a_file_of_the_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.setting, "max_ai_home", tmp_path / "home")
    seen: list[MaxAIApp] = []

    async def run_async(self: MaxAIApp) -> None:
        seen.append(self)

    monkeypatch.setattr(MaxAIApp, "run_async", run_async)
    (tmp_path / "work").mkdir()
    # 1. No store: one of SQLite, in the user's folder, named after the agent; /activity has its file.
    before = os.umask(0o022)  # what most machines have: others may read what is made
    try:
        async with make_agent(tmp_path) as agent:
            await run_cli(agent, user_id="marvin")
            store = seen[0].store
            assert isinstance(store, SQLiteSessionStore)
            assert store.path == tmp_path / "home" / "sessions" / f"{agent.name}.db"
            assert seen[0]._activity is not None
            # The server runs the agent for the CLI: the spans shown are the ones it keeps.
            served = seen[0].server
            assert served is not None and served.store is store
            assert seen[0]._activity.kept is served.kept
            # Only the user reads them, whatever the umask: the folder and the file.
            assert store.path.parent.stat().st_mode & 0o777 == 0o700
            assert store.path.stat().st_mode & 0o777 == 0o600
    finally:
        os.umask(before)
    # 2. A store given by the host is the one used.
    async with make_agent(tmp_path) as agent:
        given = SQLiteSessionStore(tmp_path / "mine.db")
        await run_cli(agent, user_id="marvin", store=given)
        assert seen[1].store is given


def test_the_name_of_the_file_has_only_plain_characters(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.setting, "max_ai_home", tmp_path)
    assert AgentServer.own_store("my agent/../x").path.name == "my_agent_.._x.db"
    assert AgentServer.own_store("../").path.name == "agent.db"


def test_cli_starts_the_interface_from_a_plain_script(tmp_path, monkeypatch):
    seen: list[MaxAIApp] = []

    async def run_async(self: MaxAIApp) -> None:
        seen.append(self)

    monkeypatch.setattr(MaxAIApp, "run_async", run_async)
    (tmp_path / "work").mkdir()
    agent = Agent("demo", "d", "i", EchoLLM(), sandbox=LocalSandbox(str(tmp_path / "work")))
    cli.cli(agent, user_id="marvin")
    assert seen[0].agent is agent and seen[0].user_id == "marvin"


async def test_saved_permissions_that_cannot_be_read_stop_the_cli_and_stay_as_they_are(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.setting, "max_ai_home", tmp_path / "home")
    started: list[MaxAIApp] = []

    async def run_async(self: MaxAIApp) -> None:
        started.append(self)

    monkeypatch.setattr(MaxAIApp, "run_async", run_async)
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        # A deny list with a mode that does not exist: starting anyway would drop the denial.
        file = MaxAIApp.permissions_file(agent.name, "marvin")
        file.parent.mkdir(parents=True)
        file.write_text("mode: whatever\ndeny:\n  - bash\n")
        await run_cli(agent, user_id="marvin")

        assert started == []
        assert str(file) in capsys.readouterr().out
        assert file.read_text() == "mode: whatever\ndeny:\n  - bash\n"
