"""The subagents the agent starts: one block a turn in the chat that opens to
each one and its steps, a bar over the prompt that stays, and a window with all of them."""

from __future__ import annotations

import asyncio

from textual.widgets import Static

from max_ai.agents import Agent
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.function_as_tool import FunctionAsTool
from max_ai.capabilities.tools.spawn_agent import SpawnAgentTool
from max_ai.core.messages import HARNESS_SOURCE, AssistantMessage, ToolCall, UserMessage
from max_ai.interface.cli.app import MaxAIApp
from max_ai.interface.cli.blocks import AssistantBlock, ToolBlock
from max_ai.interface.cli.panel import PanelScreen
from max_ai.interface.cli.subagents import Subagent, SubagentBlock, SubagentsBar, SubagentsBlock
from max_ai.types.tool_call import ToolResult
from max_ai.types.tools import ToolApprovalMode
from tests.cli.test_sessions import idle, say, texts
from tests.middleware.fakes import FakeClient
from tests.middleware.fakes import say as says


def asks(tool: str, **parameters: object) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id=f"c-{tool}", tool_name=tool, parameters=parameters)
    ])


def look(path: str) -> str:
    """Looks at a folder."""
    return "seen"


def spawn(call: str, description: str, task: str) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id=call, tool_name=SpawnAgentTool.TOOL_NAME, parameters={"description": description, "task": task})
    ])


async def test_the_agents_of_a_turn_are_one_block_a_bar_and_a_window(tmp_path):
    (tmp_path / "work").mkdir()
    # The agent sends two subagents, one after the other; the first looks once.
    client = FakeClient(
        spawn("s1", "Sales notes", "read the notes of sales\nand report"),
        asks("look", path="notes/sales"), says("three carts were left"),
        spawn("s2", "Support notes", "read the notes of support"), says("41 tickets"),
        says("Sales lost three carts; support got 41 tickets."),
    )
    tools = [SpawnAgentTool(), FunctionAsTool(look, approval_mode=ToolApprovalMode.AUTO_APPROVED)]
    agent = Agent("demo", "d", "i", client, toolset=tools, sandbox=LocalSandbox(str(tmp_path / "work")))
    try:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test(size=(140, 40)) as pilot:
            bar = app.query_one("#subagents", SubagentsBar)
            assert not bar.display
            await say(app, pilot, "what do sales and support say?")
            await pilot.pause(0.3)
            # 1. In the chat: one folded block for both, as a tool's.
            group = app.query_one(SubagentsBlock)
            assert not app.query(ToolBlock) and group.has_class("-collapsed")
            title = group.query_one(".title", Static)
            assert "2 agents" in str(title.render()) and "expand" in str(title.render())
            # A click opens one line for each; a click on one opens its steps.
            await pilot.click(".title")
            await pilot.pause(0.2)
            first, second = app.query(SubagentBlock)
            assert not group.has_class("-collapsed") and first.has_class("-collapsed")
            # Each says its short title, not its whole task.
            assert "Sales notes" in str(first.query_one(".header", Static).render())
            assert "read the notes" not in str(first.query_one(".header", Static).render())
            assert "Support notes" in str(second.query_one(".header", Static).render())
            await pilot.click(SubagentBlock)  # a real click: the first one
            await pilot.pause(0.2)
            steps = first.query_one(".body", Static)
            # Its tokens are its own two model calls: 1,000 in and 100 out each.
            assert "notes/sales" in str(steps.render()) and "done · 1 tool" in str(steps.render())
            assert "2 calls · 2.2k tokens" in str(steps.render())
            assert not group.has_class("-collapsed") and second.has_class("-collapsed")
            # A tick with nothing new draws the steps nowhere again: no blinking.
            drawn = steps.render()
            app._refresh_subagents()
            assert steps.render() is drawn
            # What the subagents spent is in the turn's count: 3 calls of the agent, 3 of theirs.
            assert app._tokens_input == 6000 and app._tokens_output == 600
            # 2. Over the prompt: the bar stays once the turn is over.
            assert bar.display and "2 agents done" in str(bar.render())
            # 3. A click on it opens the window: each one's task, steps and answer.
            await pilot.click("#subagents")
            await pilot.pause(0.3)
            assert isinstance(app.screen, PanelScreen)
            shown = app.screen.query_one("#panel-detail", Static)
            assert "read the notes of support" in str(shown.render()) and "41 tickets" in str(shown.render())
            drawn = shown.render()
            app._refresh_subagents()
            assert shown.render() is drawn
            await pilot.press("escape")
            await pilot.pause(0.3)
            assert not isinstance(app.screen, PanelScreen)
    finally:
        await agent.close()


def test_enter_stops_only_a_subagent_that_works():
    working, ended = Subagent("task a", "Title a"), Subagent("task b", "Title b")
    ended.finish(ToolResult.execution_error("c2", SpawnAgentTool.STOPPED_BY_USER))
    first, second = Subagent.tabs({"c1": working, "c2": ended})[Subagent.TAB]
    # The row of one that works has the call to stop; one that ended has none.
    assert first.key == "c1" and second.key == ""
    assert "Title a" in first.line.plain and "task a" in first.detail.plain
    assert ended.state == "stopped" and "stopped" in second.detail.plain


class Hangs(FakeClient):
    """The parent starts one subagent that never ends, then answers with what came back."""

    async def complete(self, messages, tools, output_format):  # type: ignore[override]
        sent = str(messages)
        if "Task:" in sent:
            await asyncio.sleep(30)
        self.replies = [says("end") if "tool_call_id" in sent else spawn("s1", "Sales notes", "read them")]
        return await super().complete(messages, tools, output_format)


async def test_the_stop_button_stops_that_subagent_and_the_turn_goes_on(tmp_path):
    (tmp_path / "work").mkdir()
    agent = Agent("demo", "d", "i", Hangs(), toolset=[SpawnAgentTool()], sandbox=LocalSandbox(str(tmp_path / "work")))
    try:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test(size=(140, 40)) as pilot:
            app.query_one("#prompt").text = "go"
            await pilot.press("enter")
            await pilot.pause(1)
            # The subagent works: open the turn's agents, and its line has the button.
            await pilot.click(".title")
            await pilot.pause(0.2)
            block = app.query_one(SubagentBlock)
            header = block.query_one(".header", Static)
            line = str(header.render())
            assert block.subagent.running and "stop" in line
            # A click on the button, not on the rest of the line.
            await pilot.click(header, offset=(line.index("stop") + 1, 0))
            await idle(app, pilot)
            assert block.subagent.state == "stopped" and block.has_class("-collapsed")
            assert "stop " not in str(header.render())
            # The turn went on to its answer.
            assert "end" in texts(app, AssistantBlock)[-1]
    finally:
        await agent.close()


async def test_one_sent_to_the_background_is_shown_working_until_the_agent_is_told(tmp_path):
    (tmp_path / "work").mkdir()
    door = asyncio.Event()

    async def wait() -> str:
        """Waits."""
        await door.wait()
        return "ready"

    client = FakeClient(spawn("s1", "Sales notes", "read them"), asks("wait"), says("it works"),
                        says("three carts were left"), says("Sales lost three."))
    tools = [SpawnAgentTool(), FunctionAsTool(wait, approval_mode=ToolApprovalMode.AUTO_APPROVED)]
    agent = Agent("demo", "d", "i", client, toolset=tools, sandbox=LocalSandbox(str(tmp_path / "work")))
    try:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test(size=(140, 40)) as pilot:
            app.server.send(app.talk, "what do sales say?")
            while client.calls < 2:
                await pilot.pause(0.05)
            await pilot.pause(0.2)
            # 1. Something is written: the turn ends and the subagent is still shown at work.
            app.server.send(app.talk, "how is it going?")
            async with asyncio.timeout(5):
                while app.talk.busy:
                    await pilot.pause(0.05)
            await pilot.pause(0.2)
            one = app._subagents["s1"]
            assert one.running and one.sent and "in the background" in one.state and app._tasks_running() == 1
            # 2. It ends, the agent tells it, and what it answered is its own.
            door.set()
            async with asyncio.timeout(15):
                while one.running:
                    await pilot.pause(0.05)
            assert one.state == "done" and one.answer == "three carts were left"
            assert app._tasks_running() == 0
    finally:
        await agent.close()


def test_each_one_in_the_background_shows_its_own_answer_also_with_the_same_title():
    def note(label: str, text: str) -> UserMessage:
        return UserMessage(source=HARNESS_SOURCE, content=f"[harness] The task you left running with {label} ended. "
                                                          f"Its result:\n{text}")

    app = MaxAIApp(Agent("demo", "d", "i", FakeClient(), toolset=[SpawnAgentTool()]), session_id="demo1")
    label = f"{SpawnAgentTool.TOOL_NAME} (Notes)"
    # The second one's answer names the first: only the line that says who ended counts.
    app.context.messages += [note(label, "first"), note(f"{label} #2", f"It failed: {label} ended. too soon")]
    app._subagents = {
        "a": Subagent("x", title="Notes", sent=label), "b": Subagent("y", title="Notes", sent=f"{label} #2"),
    }
    app._end_sent_subagents()
    one, two = app._subagents["a"], app._subagents["b"]
    assert one.ok and one.answer == "first"
    assert not two.ok and two.answer.endswith("too soon")
