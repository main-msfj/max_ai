"""A turn stopped with its ``CancellationToken``: every tool hears it, the turn
ends without an error and the conversation goes on."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
import uvicorn
from mcp.server import MCPServer

from max_ai.agents import Agent
from max_ai.base.tools import ToolContext
from max_ai.capabilities.mcp import HTTPServerConfig
from max_ai.capabilities.tools.function_as_tool import FunctionAsTool
from max_ai.core.cancellation import CancellationToken
from max_ai.core.harness import messages as harness
from max_ai.core.messages import AssistantMessage, ToolCall
from max_ai.types.completions import LLMChunk
from max_ai.types.run_context import RunContext
from max_ai.types.tools import ToolApprovalMode
from tests.middleware.fakes import FakeClient, say


def asks(*names: str) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id=f"c-{name}", tool_name=name, parameters={}) for name in names
    ])


def agent(*replies: AssistantMessage, tools=(), **more) -> Agent:
    return Agent("a", "d", "i", FakeClient(*replies), toolset=[
        FunctionAsTool(tool, approval_mode=ToolApprovalMode.AUTO_APPROVED, read_only=True) for tool in tools
    ], **more)


async def stopped(one: Agent, ctx: RunContext, after: float = 0.3):
    """Run a turn and stop it with its token; how it ended and how long that took."""
    token = CancellationToken()
    turn = asyncio.create_task(one.run("go", ctx, cancellation=token))
    await asyncio.sleep(after)
    began = time.monotonic()
    token.cancel()
    return await asyncio.wait_for(turn, 5), time.monotonic() - began


def is_told(ctx: RunContext) -> bool:
    return ctx.messages[-1].text().endswith(harness.TURN_INTERRUPTED)


async def test_it_stops_the_model_and_the_conversation_goes_on():
    class Slow(FakeClient):
        async def complete(self, messages, tools, output_format):  # type: ignore[override]
            if not self.calls:
                self.calls += 1
                await asyncio.sleep(30)
            return await super().complete(messages, tools, output_format)

    one, ctx = Agent("a", "d", "i", Slow(say("here again"))), RunContext(user_id="u", session_id="s")
    state, took = await stopped(one, ctx)
    assert state.finish_reason == "cancelled" and took < 1
    assert [m.role for m in ctx.messages] == ["user", "user"] and is_told(ctx)
    # The next turn takes a new token, or none.
    assert (await one.run("and now?", ctx)).text == "here again"


class Drafting(FakeClient):
    """Its first answer sends these pieces and then never ends."""

    def __init__(self, *pieces: LLMChunk) -> None:
        super().__init__(say("and lived happily"))
        self.pieces = pieces

    async def complete_stream(self, messages, tools, output_format):  # type: ignore[override]
        if self.calls:
            async for chunk in super().complete_stream(messages, tools, output_format):
                yield chunk
            return
        self.calls += 1
        for piece in self.pieces:
            yield piece
        await asyncio.sleep(30)


async def stopped_drafting(*pieces: LLMChunk) -> tuple[Agent, RunContext]:
    one, ctx, token = Agent("a", "d", "i", Drafting(*pieces)), RunContext(user_id="u", session_id="s"), CancellationToken()
    asyncio.get_running_loop().call_later(0.3, token.cancel)
    async for event in one.run_stream_events("tell me a story", ctx, stream=True, cancellation=token):
        pass
    assert event.finish_reason == "cancelled" and is_told(ctx)
    return one, ctx


async def test_the_text_it_had_shown_stays_and_the_model_gets_it_back():
    one, ctx = await stopped_drafting(
        LLMChunk(content="", thinking="a dog?", is_complete=False),
        LLMChunk(content="Once upon ", is_complete=False), LLMChunk(content="a time", is_complete=False),
        LLMChunk(content="", writing='{"path": "sto', is_complete=False),
    )
    # The text alone, before the note that it was interrupted.
    assert [m.role for m in ctx.messages] == ["user", "assistant", "user"]
    draft = ctx.messages[1]
    assert isinstance(draft, AssistantMessage) and draft.text() == "Once upon a time"
    assert not draft.thinking and not draft.tool_calls
    state = await one.run("go on", ctx)
    sent = one.client.format_messages(ctx, "i")
    assert state.text == "and lived happily" and "Once upon a time" in str(sent)


async def test_stopped_before_any_text_no_empty_message_is_left():
    _, ctx = await stopped_drafting(
        LLMChunk(content="", thinking="a dog?", is_complete=False), LLMChunk(content="\n", is_complete=False),
    )
    assert [m.role for m in ctx.messages] == ["user", "user"]


async def test_every_tool_that_runs_hears_it_also_a_function_without_async():
    heard: list[str] = []

    async def waits() -> str:
        """Wait."""
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            heard.append("waits")
            raise
        return "never"

    def counts(tool_ctx: ToolContext) -> str:
        """Count."""
        for _ in range(500):
            if tool_ctx.cancelled:
                heard.append("counts")
                return "stopped"
            time.sleep(0.01)
        return "never"

    one, ctx = agent(asks("waits", "counts"), tools=(waits, counts)), RunContext(user_id="u", session_id="s")
    state, took = await stopped(one, ctx)
    await asyncio.sleep(0.1)
    assert state.finish_reason == "cancelled" and took < 1 and sorted(heard) == ["counts", "waits"]
    # Each call has its answer, then the model is told.
    assert [m.role for m in ctx.messages] == ["user", "assistant", "tool", "tool", "user"] and is_told(ctx)


async def test_an_mcp_server_is_told_to_stop():
    steps: list[object] = []
    server = MCPServer("slow")

    @server.tool()
    async def slow() -> str:
        try:
            for number in range(8):
                await asyncio.sleep(0.25)
                steps.append(number)
        except asyncio.CancelledError:
            steps.append("stopped")
            raise
        return "done"

    served = uvicorn.Server(uvicorn.Config(server.streamable_http_app(), host="127.0.0.1", port=0, log_level="error"))
    job = asyncio.create_task(served.serve())
    while not served.started:
        await asyncio.sleep(0.01)
    config = HTTPServerConfig(
        server_id="s", url=f"http://127.0.0.1:{served.servers[0].sockets[0].getsockname()[1]}/mcp",
        approval_mode=ToolApprovalMode.AUTO_APPROVED,
    )
    one = agent(mcp=[config])
    await one._registry()  # connected: its tools have their names
    (tool,) = one._mcp.get_tools()
    one.client.replies = [asks(tool.name)]
    state, _ = await stopped(one, RunContext(user_id="u", session_id="s"), 0.7)
    await asyncio.sleep(1)
    assert state.finish_reason == "cancelled" and steps[-1] == "stopped" and 7 not in steps
    await one.close()
    served.should_exit = True
    await job


async def test_cancelled_before_it_begins_nothing_runs():
    one, ctx, token = agent(say("never")), RunContext(user_id="u", session_id="s"), CancellationToken()
    token.cancel()
    state = await one.run("go", ctx, cancellation=token)
    assert state.finish_reason == "cancelled" and one.client.calls == 0 and ctx.messages == []


async def test_another_thread_may_cancel():
    async def waits() -> str:
        """Wait."""
        await asyncio.sleep(30)
        return "never"

    one, token = agent(asks("waits"), tools=(waits,)), CancellationToken()
    threading.Timer(0.3, token.cancel).start()
    state = await asyncio.wait_for(one.run("go", cancellation=token), 5)
    assert state.finish_reason == "cancelled"


async def test_the_code_that_reads_the_events_is_never_cancelled():
    one, ctx, token = agent(say("a long answer")), RunContext(user_id="u", session_id="s"), CancellationToken()
    seen: list[str] = []
    async for event in one.run_stream_events("go", ctx, cancellation=token):
        if not seen:
            token.cancel()
            await asyncio.sleep(0.05)  # ours: it ends
        seen.append(event.event_type)
    assert len(seen) > 1 and event.finish_reason in ("cancelled", "stop")
    assert asyncio.current_task().cancelling() == 0


async def test_who_cancels_the_task_gets_the_cancel_and_the_tools_hear_it_too():
    given: list[ToolContext] = []

    async def waits(tool_ctx: ToolContext) -> str:
        """Wait."""
        given.append(tool_ctx)
        await asyncio.sleep(30)
        return "never"

    one = agent(asks("waits"), tools=(waits,))
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(one.run("go"), 0.3)
    assert given[0].cancelled
