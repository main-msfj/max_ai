"""The helpers the agent starts: one block a turn in the chat that opens to
each one and its steps, a bar over the prompt that stays, and a window with all of them."""

from __future__ import annotations

from textual.widgets import Static

from max_ai.agents import Agent
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.function_as_tool import FunctionAsTool
from max_ai.capabilities.tools.spawn_agent import SpawnAgentTool
from max_ai.core.messages import AssistantMessage, ToolCall
from max_ai.interface.cli.app import MaxAIApp
from max_ai.interface.cli.blocks import ToolBlock
from max_ai.interface.cli.helpers import HelperBlock, HelpersBar, HelpersBlock
from max_ai.interface.cli.panel import PanelScreen
from max_ai.types.tools import ToolApprovalMode
from tests.cli.test_sessions import say
from tests.middleware.fakes import FakeClient
from tests.middleware.fakes import say as says


def asks(tool: str, **parameters: object) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id=f"c-{tool}", tool_name=tool, parameters=parameters)
    ])


def look(path: str) -> str:
    """Looks at a folder."""
    return "seen"


def spawn(call: str, task: str) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id=call, tool_name=SpawnAgentTool.TOOL_NAME, parameters={"task": task})
    ])


async def test_the_agents_of_a_turn_are_one_block_a_bar_and_a_window(tmp_path):
    (tmp_path / "work").mkdir()
    # The agent sends two helpers, one after the other; the first looks once.
    client = FakeClient(
        spawn("s1", "read the notes of sales\nand report"),
        asks("look", path="notes/sales"), says("three carts were left"),
        spawn("s2", "read the notes of support"), says("41 tickets"),
        says("Sales lost three carts; support got 41 tickets."),
    )
    tools = [SpawnAgentTool(), FunctionAsTool(look, approval_mode=ToolApprovalMode.AUTO_APPROVED)]
    agent = Agent("demo", "d", "i", client, toolset=tools, sandbox=LocalSandbox(str(tmp_path / "work")))
    try:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test(size=(140, 40)) as pilot:
            bar = app.query_one("#helpers", HelpersBar)
            assert not bar.display
            await say(app, pilot, "what do sales and support say?")
            await pilot.pause(0.3)
            # 1. In the chat: one folded block for both, as a tool's.
            group = app.query_one(HelpersBlock)
            assert not app.query(ToolBlock) and group.has_class("-collapsed")
            title = group.query_one(".title", Static)
            assert "2 agents" in str(title.render()) and "expand" in str(title.render())
            # A click opens one line for each; a click on one opens its steps.
            await pilot.click(".title")
            await pilot.pause(0.2)
            first, second = app.query(HelperBlock)
            assert not group.has_class("-collapsed") and first.has_class("-collapsed")
            assert "read the notes of sales" in str(first.query_one(".header", Static).render())
            assert "read the notes of support" in str(second.query_one(".header", Static).render())
            await pilot.click(HelperBlock)  # a real click: the first one
            await pilot.pause(0.2)
            steps = first.query_one(".body", Static)
            # Its tokens are its own two model calls: 1,000 in and 100 out each.
            assert "notes/sales" in str(steps.render()) and "done · 1 tool" in str(steps.render())
            assert "2.2k tokens" in str(steps.render())
            assert not group.has_class("-collapsed") and second.has_class("-collapsed")
            # A tick with nothing new draws the steps nowhere again: no blinking.
            drawn = steps.render()
            app._refresh_helpers()
            assert steps.render() is drawn
            # What the helpers spent is in the turn's count: 3 calls of the agent, 3 of theirs.
            assert app._tokens_input == 6000 and app._tokens_output == 600
            # 2. Over the prompt: the bar stays once the turn is over.
            assert bar.display and "2 agents done" in str(bar.render())
            # 3. A click on it opens the window: each one's task, steps and answer.
            await pilot.click("#helpers")
            await pilot.pause(0.3)
            assert isinstance(app.screen, PanelScreen)
            shown = app.screen.query_one("#panel-detail", Static)
            assert "read the notes of support" in str(shown.render()) and "41 tickets" in str(shown.render())
            drawn = shown.render()
            app._refresh_helpers()
            assert shown.render() is drawn
            await pilot.press("escape")
            await pilot.pause(0.3)
            assert not isinstance(app.screen, PanelScreen)
    finally:
        await agent.close()
