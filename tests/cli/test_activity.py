"""The CLI's /activity: the turns of a conversation and the spans of each, kept in the session file."""

from __future__ import annotations

from textual.widgets import Static

from max_ai.agents import Agent
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.session_store.local import LocalSessionStore
from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.interface.cli.app import MaxAIApp
from max_ai.interface.cli.blocks import NoteLine, QuestionForm
from max_ai.interface.cli.panel import PanelScreen
from tests.cli.test_sessions import EchoLLM, make_agent, say


def lines(app) -> list[str]:
    return [str(line.render()) for line in app.query(NoteLine)]


async def command(app, pilot, text: str) -> None:
    app.query_one("#prompt").text = text
    await pilot.press("enter")
    await pilot.pause(0.5)


async def test_a_turn_is_picked_then_one_of_its_spans_is_read_whole(tmp_path):
    (tmp_path / "work").mkdir()
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    await store.connect()
    agent = Agent("demo", "d", "i", EchoLLM(), sandbox=LocalSandbox(str(tmp_path / "work")))
    try:
        app = MaxAIApp(agent, store=store, user_id="marvin", session_id="demo1")
        async with app.run_test(size=(140, 40)) as pilot:
            await say(app, pilot, "hola")
            await say(app, pilot, "otra vez")
            # 1. A window of its own with the two turns, the newest first, and all each did.
            await command(app, pilot, "/activity")
            screen = app.screen
            assert isinstance(screen, PanelScreen)
            shown = [entry.line.plain for entry in screen.tabs["Activity"]]
            asked = [line for line in shown if line.startswith("●")]
            assert "otra vez" in asked[0] and "hola" in asked[1]
            assert sum("model fake" in line for line in shown) == 2
            # 2. The row under the cursor is shown whole at the right: the turn, then its model call.
            detail = screen.query_one("#panel-detail", Static)
            assert "invoke_agent demo" in str(detail.render())
            await pilot.press("down")
            await pilot.pause(0.2)
            said = str(detail.render())
            assert "gen_ai.request.model" in said and "max_ai.step" in said
            # 3. Esc closes it, and the chat is as it was: nothing was written in it.
            before = len(lines(app))
            await pilot.press("escape")
            await pilot.pause(0.3)
            assert not isinstance(app.screen, PanelScreen) and not app._busy
            assert len(lines(app)) == before and list(app.query(QuestionForm)) == []
    finally:
        await agent.close()
        await store.disconnect()


async def test_without_a_file_of_sessions_there_is_no_activity_to_show(tmp_path):
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        # A store that is not SQLite has no file to keep the spans in.
        store = LocalSessionStore(tmp_path / "sessions")
        app = MaxAIApp(agent, store=store, user_id="marvin", session_id="demo1")
        async with app.run_test() as pilot:
            await command(app, pilot, "/activity")
            assert any("Activity is kept with the conversations" in line for line in lines(app))
            assert list(app.query(QuestionForm)) == []
