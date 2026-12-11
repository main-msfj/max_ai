"""The CLI's /settings: the user's own rules, seen and edited as JSON."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from textual.widgets import Static, TextArea

from max_ai.core.harness.permission import AgentPolicy
from max_ai.interface.cli import app as cli_app
from max_ai.interface.cli.app import MaxAIApp
from max_ai.interface.cli.blocks import NoteLine
from max_ai.interface.cli.settings import SettingsScreen
from tests.cli.test_sessions import make_agent


def lines(app) -> list[str]:
    return [str(line.render()) for line in app.query(NoteLine)]


async def edit(app, pilot, text: str | None, key: str) -> None:
    """Open /settings, write ``text`` in the editor (None: leave it), and press ``key``."""
    app.query_one("#prompt").text = "/settings"
    await pilot.press("enter")
    await pilot.pause(0.4)
    assert isinstance(app.screen, SettingsScreen)
    if text is not None:
        app.screen.query_one(TextArea).text = text
    await pilot.press(key)
    await pilot.pause(0.4)


async def test_the_rules_are_seen_as_json_and_what_is_saved_is_kept(tmp_path):
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test() as pilot:
            # 1. With no rules the editor shows the three lists, empty; two are written and saved.
            app.query_one("#prompt").text = "/settings"
            await pilot.press("enter")
            await pilot.pause(0.4)
            assert json.loads(app.screen.query_one(TextArea).text) == {"allow": [], "ask": [], "deny": []}
            await pilot.press("escape")
            await pilot.pause(0.2)
            written = {"allow": ["bash(git status:*)"], "deny": ["bash(curl *)"]}
            await edit(app, pilot, json.dumps(written), "ctrl+s")
            chosen = agent.policy.permission
            assert (chosen.allow, chosen.ask, chosen.deny) == (["bash(git status:*)"], [], ["bash(curl *)"])
            assert any("permissions: 2 added, 0 taken out" in line for line in lines(app))
            # Saved whole in the user's file: no sandbox is started for it.
            file = MaxAIApp.permissions_file(agent.name, "marvin")
            assert file.read_text() == "allow:\n- bash(git status:*)\ndeny:\n- bash(curl *)\n"
            assert agent._boxes == {}
            # 2. Opened again it shows them; one is taken out and one changed.
            await edit(app, pilot, json.dumps({"allow": ["bash(git log:*)"]}), "ctrl+s")
            assert (chosen.allow, chosen.ask, chosen.deny) == (["bash(git log:*)"], [], [])
            assert any("permissions: 1 added, 2 taken out" in line for line in lines(app))
            assert file.read_text() == "allow:\n- bash(git log:*)\n"
            assert not app._busy and not isinstance(app.screen, SettingsScreen)


async def test_what_cannot_be_kept_is_said_and_the_editor_stays(tmp_path):
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test() as pilot:
            # 1. Not JSON: the editor stays open and says why.
            await edit(app, pilot, '{"allow": [', "ctrl+s")
            assert isinstance(app.screen, SettingsScreen)
            assert "Not JSON" in str(app.screen.query_one("#settings-error", Static).render())
            # 2. Allowing what the harness never runs: said too. Esc leaves all as it was.
            app.screen.query_one(TextArea).text = json.dumps({"allow": ["bash(sudo ls:*)"]})
            await pilot.press("ctrl+s")
            await pilot.pause(0.2)
            assert "would never apply" in str(app.screen.query_one("#settings-error", Static).render())
            await pilot.press("escape")
            await pilot.pause(0.3)
            assert agent.policy.permission.allow == [] and not MaxAIApp.permissions_file(agent.name, "marvin").exists()
            assert not app._busy and not isinstance(app.screen, SettingsScreen)


def test_only_the_three_lists_of_rules_as_text_are_read():
    assert SettingsScreen.read('{"skills": {}}') == "Only these lists: allow, ask, deny."
    assert SettingsScreen.read('{"allow": "bash"}') == "allow is a list of rules."
    assert "a rule is text" in str(SettingsScreen.read('{"ask": [1]}'))
    assert SettingsScreen.read('{"ask": [" write_file ", "write_file"]}') == {
        "allow": [], "ask": ["write_file"], "deny": [],
    }


def test_a_save_of_the_permissions_that_fails_leaves_the_file_and_no_other(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_app.setting, "max_ai_home", tmp_path / "home")
    file = MaxAIApp.permissions_file("a", "marvin")
    file.parent.mkdir(parents=True)
    file.write_text("deny:\n  - bash\n")

    def fail(self: Path, target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", fail)
    app = MaxAIApp.__new__(MaxAIApp)
    app.agent, app.user_id = SimpleNamespace(name="a", policy=AgentPolicy()), "marvin"

    assert "disk full" in app._save_permissions()
    assert [one.name for one in file.parent.iterdir()] == [file.name]
    assert file.read_text() == "deny:\n  - bash\n"
