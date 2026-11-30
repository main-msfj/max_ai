"""The permission mode in the CLI: changed by the user, shown at all times."""

from __future__ import annotations

from textual.widgets import Static

from max_ai.cli.app import MaxAIApp
from max_ai.cli.blocks import NoteLine
from max_ai.config import setting
from max_ai.types.permission import PermissionMode
from tests.cli.test_sessions import make_agent, say

ASK, AUTO, ALWAYS = PermissionMode.ASK, PermissionMode.AUTO, PermissionMode.ALWAYS_APPROVE


def usage(app: MaxAIApp) -> str:
    return str(app.query_one("#usage", Static).render())


def notes(app: MaxAIApp) -> list[str]:
    return [str(note.render()) for note in app.query(NoteLine)]


async def test_shift_tab_goes_through_the_modes_and_the_line_below_shows_the_one_in_use(tmp_path):
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent)
        async with app.run_test() as pilot:
            await pilot.pause(0.2)
            session = app.context.session_id or ""
            assert agent.permission_mode(session) is ASK and " · ask · " in usage(app)
            # Each press is the next one, around; the agent is told at once.
            for mode in (AUTO, ALWAYS, ASK):
                await pilot.press("shift+tab")
                await pilot.pause(0.1)
                assert agent.permission_mode(session) is mode
                assert f" · {mode.value} · " in usage(app)
                assert notes(app)[-1].startswith(f"mode: {mode.value} · ")


async def test_the_mode_can_be_picked_by_name_and_a_wrong_name_changes_nothing(tmp_path):
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent)
        async with app.run_test() as pilot:
            await pilot.pause(0.2)
            session = app.context.session_id or ""
            await say(app, pilot, "/mode always-approve")
            assert agent.permission_mode(session) is ALWAYS
            # On the user's own machine, what is dangerous is still asked: it is said.
            assert "still asked" in notes(app)[-1] and "keys is always asked" in notes(app)[-1]
            await say(app, pilot, "/mode yolo")
            assert agent.permission_mode(session) is ALWAYS
            assert "Unknown mode yolo" in notes(app)[-1]


async def test_auto_without_a_judge_model_says_it_will_ask(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_judge_model", "")
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent)
        async with app.run_test() as pilot:
            await pilot.pause(0.2)
            await say(app, pilot, "/mode auto")
            assert "no judge model is set" in notes(app)[-1]


async def test_a_new_conversation_starts_in_the_mode_of_the_settings(tmp_path):
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent)
        async with app.run_test() as pilot:
            await pilot.pause(0.2)
            await say(app, pilot, "/mode always-approve")
            first = app.context.session_id or ""
            await say(app, pilot, "/new")
            second = app.context.session_id or ""
            # The mode stays with the conversation it was picked in.
            assert second != first and agent.permission_mode(second) is ASK
            assert " · ask · " in usage(app)


async def test_the_mode_is_picked_from_a_list_with_the_arrows(tmp_path):
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent)
        async with app.run_test() as pilot:
            await pilot.pause(0.2)
            session = app.context.session_id or ""
            app.query_one("#prompt").text = "/mode"
            await pilot.press("enter")
            await pilot.pause(0.3)
            await pilot.press("down")  # ask -> auto
            await pilot.press("down")  # auto -> always-approve
            await pilot.press("enter")
            await pilot.pause(0.3)
            assert agent.permission_mode(session) is ALWAYS and not app._busy
            assert " · always-approve · " in usage(app)
