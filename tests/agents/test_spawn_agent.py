"""spawn_agent: the agent gives one task to a helper, a copy of itself with an
empty conversation, and gets its last message as the tool's result."""

from __future__ import annotations

import asyncio
import time

from max_ai.agents import Agent
from max_ai.base.tools import ToolContext
from max_ai.capabilities.tools.function_as_tool import FunctionAsTool
from max_ai.capabilities.tools.spawn_agent import SpawnAgentTool
from max_ai.core.cancellation import CancellationToken
from max_ai.core.messages import AssistantMessage, ToolCall
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord
from max_ai.types.tools import ToolApprovalMode
from tests.middleware.fakes import FakeClient, say

SPAWN = SpawnAgentTool.TOOL_NAME


def asks(tool: str, **parameters: object) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id=f"c-{tool}", tool_name=tool, parameters=parameters)
    ])


class Seen(FakeClient):
    """Keeps what each call was sent: its messages and its tools, as text."""

    def __init__(self, *replies: AssistantMessage) -> None:
        super().__init__(*replies)
        self.sent: list[tuple[str, str]] = []

    async def complete(self, messages, tools, output_format):  # type: ignore[override]
        self.sent.append((str(messages), str(tools)))
        return await super().complete(messages, tools, output_format)


def result_of(ctx: RunContext) -> str:
    """What the parent's model was told by spawn_agent."""
    return next(m for m in ctx.messages if m.role == "tool").text()


async def test_the_helper_starts_empty_and_its_answer_is_the_result():
    # The parent asks for a helper, the helper answers, the parent answers.
    client = Seen(asks(SPAWN, task="count the files"), say("there are 7"), say("7 files"))
    one, ctx = Agent("a", "d", "i", client, toolset=[SpawnAgentTool()]), RunContext(user_id="u", session_id="s")
    state = await one.run("how many files? the secret word is banana", ctx)
    assert state.text == "7 files" and "there are 7" in result_of(ctx)
    # The helper saw its task and nothing of the parent's conversation.
    parent, helper = client.sent[0], client.sent[1]
    assert "count the files" in helper[0] and "banana" not in helper[0]
    # Only the parent is offered the tool that starts helpers.
    assert SPAWN in parent[1] and SPAWN not in helper[1]
    # The helper's messages never enter the parent's conversation.
    assert [m.role for m in ctx.messages] == ["user", "assistant", "tool", "assistant"]


async def test_a_helper_that_does_not_finish_is_an_error_with_its_reason():
    def danger() -> str:
        """Needs approval."""
        return "done"

    # The helper calls a tool that waits for approval: nobody can give it yet.
    client = FakeClient(asks(SPAWN, task="do it"), asks("danger"), say("I could not"))
    tools = [SpawnAgentTool(), FunctionAsTool(danger, approval_mode=ToolApprovalMode.ASK_APPROVED)]
    one, ctx = Agent("a", "d", "i", client, toolset=tools), RunContext(user_id="u", session_id="s")
    state = await one.run("go", ctx)
    assert state.text == "I could not" and state.finish_reason == "stop"
    assert "waiting_for_user" in result_of(ctx)
    # The helper's open call is not the parent's: nothing waits in its conversation.
    assert not ctx.tool_state.records or all(r.is_consumed for r in ctx.tool_state.records.values())


async def test_a_helper_that_fails_never_ends_the_parents_turn():
    one = Agent("a", "d", "i", FakeClient(asks(SPAWN, task="x"), say("alone then")), toolset=[SpawnAgentTool()])

    async def broken(*args: object, **more: object) -> tuple[str, str]:
        raise RuntimeError("provider down")

    one._spawn = broken  # type: ignore[method-assign]
    ctx = RunContext(user_id="u", session_id="s")
    state = await one.run("go", ctx)
    assert state.text == "alone then" and SpawnAgentTool.FAILED in result_of(ctx)
    assert "provider down" not in result_of(ctx)


async def test_stopping_the_turn_stops_the_helper():
    class Slow(FakeClient):
        async def complete(self, messages, tools, output_format):  # type: ignore[override]
            if self.calls == 1:  # the helper's first call
                self.calls += 1
                await asyncio.sleep(30)
            return await super().complete(messages, tools, output_format)

    one = Agent("a", "d", "i", Slow(asks(SPAWN, task="x")), toolset=[SpawnAgentTool()])
    ctx, token = RunContext(user_id="u", session_id="s"), CancellationToken()
    turn = asyncio.create_task(one.run("go", ctx, cancellation=token))
    await asyncio.sleep(0.3)
    began = time.monotonic()
    token.cancel()
    state = await asyncio.wait_for(turn, 5)
    assert state.finish_reason == "cancelled" and time.monotonic() - began < 1


async def test_a_helper_cannot_start_helpers():
    # In a helper's turn the tool context has no way to start one.
    record = ToolCallRecord(id="c1", tool_name=SPAWN, parameters={"task": "x"})
    result = await SpawnAgentTool().execute(record, ToolContext(RunContext()))
    assert not result.success and SpawnAgentTool.NOT_HERE in str(result.error)


def test_an_agent_with_the_tool_is_stored_and_built_again(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")  # the key is never stored with the agent
    one = Agent("a", "d", "i", FakeClient(), toolset=[SpawnAgentTool()])
    again = Agent.deserialize(one.serialize())
    assert any(isinstance(tool, SpawnAgentTool) for tool in again.toolset)
