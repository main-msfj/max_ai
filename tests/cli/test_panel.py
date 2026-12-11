"""The CLI's windows of tabs: /tools, /mcp and /skills are one window; /config changes what the CLI is set to."""

from __future__ import annotations

from textual.widgets import OptionList, Static

from max_ai.interface.cli.app import MaxAIApp
from max_ai.interface.cli.blocks import NoteLine
from max_ai.interface.cli.panel import PanelScreen
from max_ai.interface.cli.settings import SettingsScreen
from max_ai.types.permission import PermissionMode
from tests.cli.test_sessions import make_agent


async def command(app, pilot, text: str) -> None:
    app.query_one("#prompt").text = text
    await pilot.press("enter")
    await pilot.pause(0.5)


def detail(app) -> str:
    return str(app.screen.query_one("#panel-detail", Static).render())


async def test_tools_mcp_and_skills_are_tabs_of_one_window(tmp_path):
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test(size=(140, 40)) as pilot:
            app._skills = [("report", "Writes the weekly report.")]
            notes = len(app.query(NoteLine))
            # 1. /tools opens the window at its tools; the one under the cursor is shown whole.
            await command(app, pilot, "/tools")
            screen = app.screen
            assert isinstance(screen, PanelScreen) and screen.at == "Tools"
            assert list(screen.tabs) == ["Tools", "MCP", "Skills", "Agents"]
            first = screen.tabs["Tools"][0].line.plain.split()[0]
            assert first in detail(app) and "parameters" in detail(app)
            # shift+↓ moves the right side, for what does not fit; the cursor stays on its row.
            await pilot.press("shift+down", "shift+up")
            assert screen.query_one(OptionList).highlighted == 0
            # 2. → goes to the next tab and around; the chat got nothing.
            await pilot.press("tab")
            assert screen.at == "MCP" and "no MCP servers" in screen.tabs["MCP"][0].line.plain
            await pilot.press("right")
            await pilot.pause(0.2)
            assert screen.at == "Skills" and "Writes the weekly report." in detail(app)
            await pilot.press("escape")
            await pilot.pause(0.3)
            assert not isinstance(app.screen, PanelScreen) and not app._busy
            assert len(app.query(NoteLine)) == notes
            # 3. /skills opens it at the skills; enter leaves the skill written in the message.
            await command(app, pilot, "/skills")
            assert app.screen.at == "Skills"
            await pilot.press("enter")
            await pilot.pause(0.3)
            assert not isinstance(app.screen, PanelScreen)
            assert app.query_one("#prompt").text == "/report "
            # 4. /agents opens it at the other agents; this one was given none.
            await command(app, pilot, "/agents")
            assert app.screen.at == "Agents" and "no other agents" in app.screen.tabs["Agents"][0].line.plain
            await pilot.press("escape")
            await pilot.pause(0.3)


async def test_config_changes_the_mode_thinking_and_verbose_and_opens_the_rules(tmp_path):
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test(size=(140, 40)) as pilot:
            await command(app, pilot, "/config")
            screen = app.screen
            assert isinstance(screen, PanelScreen)
            assert list(screen.tabs) == ["Mode", "Thinking", "Verbose", "Settings"]
            used = lambda tab: [e.line.plain.split()[1] for e in screen.tabs[tab] if e.line.plain.startswith("●")]  # noqa: E731
            # 1. The first tab is the mode: a row each, the one in use marked; enter picks another.
            assert used("Mode") == [app._mode().value]
            await pilot.press("down", "enter")
            await pilot.pause(0.2)
            assert app._mode() is PermissionMode.AUTO and used("Mode") == ["auto"]
            # 2. → is the next tab: thinking, then verbose, picked the same way.
            await pilot.press("right", "down", "enter")
            await pilot.pause(0.2)
            assert screen.at == "Thinking" and not app.show_thinking and used("Thinking") == ["hidden"]
            await pilot.press("right", "down", "enter")
            await pilot.pause(0.2)
            assert screen.at == "Verbose" and app.verbose and used("Verbose") == ["on"]
            # 3. A key of the chat does nothing under the window.
            await pilot.press("ctrl+o")
            assert app.verbose
            # 4. The last tab is the rules: enter opens their editor; esc there comes back to that tab.
            await pilot.press("right")
            await pilot.pause(0.2)
            assert screen.at == "Settings" and '"allow"' in detail(app)
            await pilot.press("enter")
            await pilot.pause(0.5)
            assert isinstance(app.screen, SettingsScreen)
            await pilot.press("escape")
            await pilot.pause(0.5)
            assert isinstance(app.screen, PanelScreen) and app.screen.at == "Settings"
            await pilot.press("escape")
            await pilot.pause(0.3)
            assert not isinstance(app.screen, PanelScreen) and not app._busy


def test_a_tool_whose_schema_is_not_a_mapping_is_still_shown():
    from max_ai.interface.cli.panel import Catalog

    class Odd:
        name, description, approval_mode, read_only, deferred = "odd", None, "auto_approved", False, True
        parameters = {"properties": {"anything": True, "kind": {"type": ["string", "null"], "enum": ["a"]}}}

    said = Catalog.tool_detail(Odd()).plain  # type: ignore[arg-type]
    assert "anything" in said and "one of: [\"a\"]" in said
    assert "odd" in Catalog.tool_line(Odd(), "odd").plain  # type: ignore[arg-type]


def test_remote_agents_have_their_own_tab_and_never_show_their_secret(monkeypatch):
    from max_ai.base import Secret
    from max_ai.capabilities.a2a import A2AAgentConfig, A2AClientManager, A2ATool
    from max_ai.capabilities.tools.ask_user import AskUserTool
    from max_ai.interface.cli.panel import Catalog

    monkeypatch.setenv("BILLING_TOKEN", "tok-SECRET")
    billing = A2AAgentConfig(
        agent_id="billing", url="https://billing.example.com",
        secret=Secret(type="bearer", keys=["BILLING_TOKEN"]),
    )
    legal = A2AAgentConfig(agent_id="legal", url="https://legal.example.com")
    tool = A2ATool(billing, "Answers questions about invoices.\n- refund: Starts a refund.", A2AClientManager())
    tabs = Catalog.tabs([AskUserTool(), tool], [], [], [billing, legal])
    # 1. The one reached is a row of its own tab, not of the tools'.
    assert [row.line.plain.split()[0] for row in tabs["Tools"]] == ["ask_user"]
    reached, down = tabs["Agents"]
    assert reached.line.plain.split()[:2] == ["agent_billing", "asks"] and "invoices" in reached.line.plain
    said = reached.detail.plain
    assert "remote agent at https://billing.example.com" in said and "refund: Starts a refund." in said
    assert "SECRET" not in said and "BILLING_TOKEN" not in said
    # 2. The one that cannot be reached is named; its row can be read and does nothing.
    assert not down.disabled and not down.key
    assert "agent_legal" in down.line.plain and "not available" in down.line.plain
    assert "https://legal.example.com" in down.detail.plain
    # 3. An agent given none says so.
    (none,) = Catalog.tabs([AskUserTool()], [], [])["Agents"]
    assert none.disabled and "no other agents" in none.line.plain
