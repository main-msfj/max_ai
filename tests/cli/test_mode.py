"""The permission mode in the CLI: changed by the user, shown at all times."""

from __future__ import annotations

from textual.widgets import Static

from max_ai.config import setting
from max_ai.interface.cli.app import MaxAIApp
from max_ai.interface.cli.blocks import NoteLine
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
            assert agent.policy.mode is ASK and " · ask · " in usage(app)
            # Each press is the next one, around; the agent is told at once.
            for mode in (AUTO, ALWAYS, ASK):
                await pilot.press("shift+tab")
                await pilot.pause(0.1)
                assert agent.policy.mode is mode
                assert f" · {mode.value} · " in usage(app)
                assert notes(app)[-1].startswith(f"mode: {mode.value} · ")


async def test_the_mode_can_be_picked_by_name_and_a_wrong_name_changes_nothing(tmp_path):
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent)
        async with app.run_test() as pilot:
            await pilot.pause(0.2)
            await say(app, pilot, "/mode always-approve")
            assert agent.policy.mode is ALWAYS
            # Nothing is asked, and here the commands run on the user's own machine: it is said.
            assert "what is denied never runs" in notes(app)[-1] and "your own machine" in notes(app)[-1]
            await say(app, pilot, "/mode yolo")
            assert agent.policy.mode is ALWAYS
            assert "Unknown mode yolo" in notes(app)[-1]


async def test_auto_without_a_judge_model_says_it_will_ask(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_judge_model", "")
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent)
        async with app.run_test() as pilot:
            await pilot.pause(0.2)
            await say(app, pilot, "/mode auto")
            assert "no judge model is set" in notes(app)[-1]


async def test_the_mode_is_the_users_kept_for_every_conversation_and_the_next_start(tmp_path):
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent)
        async with app.run_test() as pilot:
            await pilot.pause(0.2)
            await say(app, pilot, "/mode always-approve")
            first = app.context
            await say(app, pilot, "/new")
            # 1. Another conversation of the same user: the same mode.
            assert app.context.session_id != first.session_id and agent.policy.mode is ALWAYS
            assert " · always-approve · " in usage(app)
        # 2. Saved in the user's own file, which only they can read.
        file = MaxAIApp.permissions_file(agent.name, app.user_id)
        assert file.read_text() == "mode: always-approve\n" and file.stat().st_mode & 0o777 == 0o600
    # 3. The CLI started again gives it back to the agent.
    async with make_agent(tmp_path) as again:
        assert again.policy.mode is ASK
        MaxAIApp(again)
        assert again.policy.mode is ALWAYS


async def test_a_mode_set_by_the_policy_is_not_changed_from_the_cli(tmp_path):
    from max_ai.core.harness.permission import PermissionPolicy

    async with make_agent(tmp_path) as agent:
        agent.policy.policy = PermissionPolicy.load().model_copy(update={"mode": ASK})
        app = MaxAIApp(agent)
        async with app.run_test() as pilot:
            await pilot.pause(0.2)
            await pilot.press("shift+tab")
            await pilot.pause(0.1)
            assert agent.policy.mode is ASK and " · ask · " in usage(app)
            assert "set by this agent's policy (ask)" in notes(app)[-1]


async def test_the_mode_is_picked_from_a_list_with_the_arrows(tmp_path):
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent)
        async with app.run_test() as pilot:
            await pilot.pause(0.2)
            app.query_one("#prompt").text = "/mode"
            await pilot.press("enter")
            await pilot.pause(0.3)
            await pilot.press("down")  # ask -> auto
            await pilot.press("down")  # auto -> always-approve
            await pilot.press("enter")
            await pilot.pause(0.3)
            assert agent.policy.mode is ALWAYS and not app._busy
            assert " · always-approve · " in usage(app)
