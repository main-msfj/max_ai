"""A slow MCP call goes on in the program: its answer reaches who asked, later."""

from __future__ import annotations

import asyncio
import sqlite3
import typing as t
from contextlib import closing

import pytest
from mcp.types import CallToolResult, TextContent
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from max_ai.agents import Agent
from max_ai.background import BackgroundTask, BackgroundType, BackgroundWatcher
from max_ai.base.sandbox import TaskStatus
from max_ai.capabilities.mcp import MCPTool
from max_ai.capabilities.middleware import TracingMiddleware
from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.config import setting
from max_ai.core.cancellation import CancellationToken
from max_ai.core.messages import AssistantMessage, ToolCall, ToolMessage
from max_ai.errors.mcp import MCPTaskRunning
from max_ai.interface.server import AgentServer
from max_ai.types.run_context import RunContext
from max_ai.types.tools import ToolApprovalMode
from tests.middleware.fakes import FakeClient, say


class Slow:
    """The MCP servers: each call answers when the test says so."""

    max_timeout = 600

    def __init__(self) -> None:
        self.doors: dict[str, asyncio.Event] = {}
        self.cancelled: list[str] = []

    async def call_tool(self, server_id: str, name: str, arguments: dict[str, t.Any], **_: t.Any) -> CallToolResult:
        what = arguments["what"]
        try:
            await self.doors.setdefault(what, asyncio.Event()).wait()
        except asyncio.CancelledError:
            self.cancelled.append(what)
            raise
        return CallToolResult(content=[TextContent(type="text", text=f"report of {what} " * arguments.get("times", 1))])

    async def started(self, *names: str) -> None:
        async with asyncio.timeout(5):
            while not set(names) <= set(self.doors):
                await asyncio.sleep(0.01)


def asks(*names: str, **more: t.Any) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id=f"c-{name}", tool_name="docs_report", parameters={"what": name, **more}) for name in names
    ])


def agent_of(slow: Slow, *replies: AssistantMessage, **more: t.Any) -> Agent:
    schema = {"type": "object", "properties": {"what": {"type": "string"}, "times": {"type": "integer"}}}
    tool = MCPTool(
        "report", "Writes a report.", schema, t.cast(t.Any, slow), "docs",
        approval_mode=ToolApprovalMode.AUTO_APPROVED, read_only=True, deferred=False,
    )
    return Agent("a", "d", "i", FakeClient(*replies), toolset=[tool], **more)


def label(what: str) -> str:
    return f'docs_report {{"what": "{what}"}}'


def told(ctx: RunContext) -> list[str]:
    """What the harness told the model."""
    return [m.text() for m in ctx.messages if m.role == "user" and "[harness]" in m.text()]


@pytest.fixture(autouse=True)
def soon(monkeypatch):
    monkeypatch.setattr(setting, "harness_background_seconds", 0.05)
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.05)


async def test_two_users_at_once_each_gets_its_own_answer_and_the_second_ends_first():
    slow = Slow()
    agent = agent_of(slow, asks("one"), say("wait"), asks("two"), say("wait"), say("b"), say("a"))
    ana, bea = (RunContext(user_id=user, session_id="s") for user in ("ana", "bea"))
    # 1. Both turns end while their calls still work, and the model knows it.
    await agent.run("one", ana)
    await agent.run("two", bea)
    assert ana.host_tasks == {"c-one": label("one")} and bea.host_tasks == {"c-two": label("two")}
    (answer,) = [m for m in ana.messages if isinstance(m, ToolMessage)]
    assert "still working" in answer.text() and "Do not call it again" in answer.text()
    # 2. The second ends first: only its conversation has something to tell.
    slow.doors["two"].set()
    ended = [task async for task in BackgroundWatcher(agent).watch(bea)]
    assert ended == [BackgroundTask(BackgroundType.HOST, "c-two", TaskStatus.DONE, label("two"))]
    assert [event async for event in agent.tell_background(ana)] == []
    assert [event async for event in agent.tell_background(bea)]
    # 3. Then the first. Each one read only its own.
    slow.doors["one"].set()
    assert [task.id async for task in BackgroundWatcher(agent).watch(ana)] == ["c-one"]
    assert [event async for event in agent.tell_background(ana)]
    assert "report of two" in told(bea)[-1] and "report of one" not in "".join(told(bea))
    assert "report of one" in told(ana)[-1] and "report of two" not in "".join(told(ana))
    # 4. Told once, and nothing of them is kept.
    assert ana.host_tasks == bea.host_tasks == {} and agent.host_tasks._held == {}
    await agent.close()


async def test_the_same_session_and_call_ids_of_two_users_do_not_mix():
    slow = Slow()
    first = asks("one")
    second = AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="c-one", tool_name="docs_report", parameters={"what": "two"})])
    agent = agent_of(slow, first, say("wait"), second, say("wait"))
    ana, bea = (RunContext(user_id=user, session_id="s") for user in ("ana", "bea"))
    await agent.run("x", ana)
    await agent.run("x", bea)
    slow.doors["two"].set()
    await agent.host_tasks.wait(bea, 5)
    assert agent.host_tasks.state(ana, "c-one") is TaskStatus.RUNNING
    taken = agent.host_tasks.take(bea, "c-one")
    assert taken is not None and "report of two" in str(taken[0].result)
    await agent.close()


async def test_a_quick_call_is_answered_as_always(monkeypatch):
    monkeypatch.setattr(setting, "harness_background_seconds", 5)
    slow = Slow()
    slow.doors["one"] = asyncio.Event()
    slow.doors["one"].set()
    agent, ctx = agent_of(slow, asks("one"), say("done")), RunContext(session_id="s")
    await agent.run("x", ctx)
    (answer,) = [m for m in ctx.messages if isinstance(m, ToolMessage)]
    assert "report of one" in answer.text() and ctx.host_tasks == {} and told(ctx) == []
    await agent.close()


async def test_one_that_ends_during_the_turn_is_told_in_it():
    slow = Slow()

    class Opens(FakeClient):
        async def complete(self, *args):  # type: ignore[override]
            if self.calls == 1:
                slow.doors["one"].set()
                await asyncio.sleep(0.05)
            return await super().complete(*args)

    agent, ctx = agent_of(slow), RunContext(session_id="s")
    agent.client = Opens(asks("one"), asks("two"), say("done"))
    await agent.run("x", ctx)
    assert ["report of one" in text for text in told(ctx)] == [True] and list(ctx.host_tasks) == ["c-two"]
    await agent.close()
    assert slow.cancelled == ["two"]


async def test_a_long_answer_is_cut_as_any_other():
    slow = Slow()
    agent, ctx = agent_of(slow, asks("one", times=5000), say("wait"), say("ok")), RunContext(session_id="s")
    await agent.run("x", ctx)
    slow.doors["one"].set()
    await agent.host_tasks.wait(ctx, 5)
    assert [event async for event in agent.tell_background(ctx)]
    assert len(told(ctx)[-1]) < 20_000 and "not shown" in told(ctx)[-1]
    await agent.close()


async def test_over_the_limit_of_the_user_the_call_is_waited_for(monkeypatch):
    monkeypatch.setattr(setting, "harness_background_calls", 2)
    slow = Slow()
    agent, ctx = agent_of(slow, asks("one", "two", "three"), say("done")), RunContext(session_id="s")
    turn = asyncio.create_task(agent.run("x", ctx))
    await slow.started("one", "two", "three")
    await asyncio.sleep(0.3)
    assert not turn.done() and len(ctx.host_tasks) == 2
    # The one with no place is answered in its turn.
    (left,) = {"one", "two", "three"} - {call.removeprefix("c-") for call in ctx.host_tasks}
    slow.doors[left].set()
    await asyncio.wait_for(turn, 5)
    answers = {m.tool_call_id: m.text() for m in ctx.messages if isinstance(m, ToolMessage)}
    assert f"report of {left}" in answers[f"c-{left}"]
    await agent.close()


async def test_esc_stops_a_call_that_is_waited_for_and_leaves_the_ones_in_the_background(monkeypatch):
    slow = Slow()
    agent, ctx = agent_of(slow, asks("one"), say("wait"), asks("two")), RunContext(session_id="s")
    await agent.run("x", ctx)
    monkeypatch.setattr(agent.toolset[0], "background_after", 60)
    token = CancellationToken()
    turn = asyncio.create_task(agent.run("y", ctx, cancellation=token))
    await slow.started("two")
    token.cancel()
    assert (await asyncio.wait_for(turn, 5)).finish_reason == "cancelled"
    assert slow.cancelled == ["two"]
    assert agent.host_tasks.state(ctx, "c-one") is TaskStatus.RUNNING
    await agent.close()


async def test_one_stopped_by_the_user_is_told_as_stopped():
    slow = Slow()
    agent, ctx = agent_of(slow, asks("one"), say("wait"), say("ok")), RunContext(session_id="s")
    await agent.run("x", ctx)
    (task,) = await agent.background(ctx)
    await agent.stop_background(ctx, task)
    assert slow.cancelled == ["one"]
    assert [one.state for one in await agent.background(ctx)] == [TaskStatus.STOPPED]
    assert [event async for event in agent.tell_background(ctx)]
    assert "was stopped by the user" in told(ctx)[-1] and "Do not start it again" in told(ctx)[-1]
    await agent.close()


async def test_a_call_that_the_program_no_longer_has_is_told_as_lost():
    slow = Slow()
    agent, ctx = agent_of(slow, asks("one"), say("wait")), RunContext(session_id="s")
    await agent.run("x", ctx)
    # The conversation is saved with what it expects; the program closes and opens again.
    saved = ctx.model_dump_json()
    await agent.close()
    again, back = agent_of(slow, say("ok")), RunContext.model_validate_json(saved)
    assert [one.state for one in await again.background(back)] == [TaskStatus.LOST]
    assert [event async for event in again.tell_background(back)]
    assert "was cut when the program closed" in told(back)[-1] and back.host_tasks == {}
    await again.close()


async def test_the_watch_lasts_as_long_as_the_call(monkeypatch):
    monkeypatch.setattr(setting, "harness_task_seconds", 0.1)
    slow = Slow()
    agent, ctx = agent_of(slow, asks("one"), say("wait")), RunContext(session_id="s")
    await agent.run("x", ctx)
    asyncio.get_running_loop().call_later(0.6, slow.doors["one"].set)
    # Past the time of bash's tasks, and at once: the wait of 30 s is not finished.
    async with asyncio.timeout(3):
        assert [task.state async for task in BackgroundWatcher(agent).watch(ctx)] == [TaskStatus.DONE]
    await agent.close()


async def test_writing_sends_the_call_to_the_background_and_its_end_starts_a_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_background_seconds", 60)
    slow = Slow()
    agent = agent_of(slow, asks("one"), say("I read you"), say("here it is"))
    served = AgentServer(agent, SQLiteSessionStore(tmp_path / "s.db"))
    talk = await served.open("s1")
    served.send(talk, "the report")
    await slow.started("one")
    # 1. The user writes: the turn reads it now, not when the report ends.
    served.send(talk, "how is it going?")
    assert talk.job is not None
    await asyncio.wait_for(talk.job, 5)
    assert talk.ctx.messages[-1].text() == "I read you"
    saved = await served.store.load(served.user_id, "s1")
    assert saved is not None and saved.host_tasks == {"c-one": label("one")}
    # 2. The report ends with nobody writing: a turn tells it, and it is saved.
    slow.doors["one"].set()
    async with asyncio.timeout(5):
        while talk.busy or talk.ctx.host_tasks or talk.ctx.messages[-1].text() != "here it is":
            await asyncio.sleep(0.02)
    assert "report of one" in told(talk.ctx)[-1]
    await served.close()


async def test_nothing_goes_to_the_background_from_a_subagent():
    agent = agent_of(Slow())
    parent, child = RunContext(session_id="s"), RunContext(session_id="s")
    hook = t.cast(t.Any, None)
    from max_ai.core.tool import ToolRegistry
    registry = ToolRegistry([])
    assert (await agent._dispatcher(registry, None, parent, hook)).host is agent.host_tasks
    assert (await agent._dispatcher(registry, None, child, hook, parent=parent)).host is None
    await agent.close()


async def test_the_trace_has_the_call_to_its_real_end():
    kept, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(kept))
    slow = Slow()
    agent = agent_of(slow, asks("one", "two"), say("wait"), middlewares=[TracingMiddleware(tracer_provider=provider)])
    ctx = RunContext(session_id="s")
    await agent.run("x", ctx)
    # 1. The turn is over and its spans are kept; the calls still work.
    assert not [span for span in kept.get_finished_spans() if span.name.startswith("background")]
    await asyncio.sleep(0.3)
    slow.doors["one"].set()
    await agent.host_tasks.wait(ctx, 5)
    await agent.stop_background(ctx, BackgroundTask(BackgroundType.HOST, "c-two", TaskStatus.RUNNING, "x"))
    # 2. Each has a span under its own call, as long as the call was.
    spans = kept.get_finished_spans()
    calls = {span.attributes["gen_ai.tool.call.id"]: span for span in spans if span.name == "execute_tool docs_report"}
    ends = {span.attributes["gen_ai.tool.call.id"]: span for span in spans if span.name == "background docs_report"}
    assert all(ends[name].parent.span_id == calls[name].context.span_id for name in ("c-one", "c-two"))
    assert "still working" in calls["c-one"].attributes["gen_ai.tool.call.result"]
    assert "report of one" in ends["c-one"].attributes["gen_ai.tool.call.result"]
    assert ends["c-one"].end_time - ends["c-one"].start_time > 0.3e9
    # 3. One that was stopped says so.
    assert ends["c-two"].attributes["max_ai.cancelled"] is True
    await agent.close()


async def test_a_server_task_reaches_the_conversation_that_was_opened_again():
    class Tasks(Slow):
        async def call_tool(self, *args: t.Any, **more: t.Any) -> CallToolResult:
            await super().call_tool(*args, **more)
            raise MCPTaskRunning("t1", None)

    slow = Tasks()
    agent, ctx = agent_of(slow, asks("one"), say("wait"), say("ok")), RunContext(session_id="s")
    await agent.run("x", ctx)
    # The user leaves and comes back: the conversation is another object now.
    back = RunContext.model_validate_json(ctx.model_dump_json())
    slow.doors["one"].set()
    await agent.host_tasks.wait(back, 5)
    assert agent.host_tasks.take(back, "c-one") is not None
    assert back.mcp_tasks["t1"]["tool_name"] == "docs_report"
    await agent.close()


async def test_a_call_that_ends_does_not_shorten_the_watch_of_the_other_tasks(monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.6)
    monkeypatch.setattr(setting, "harness_task_seconds", 0.6)
    slow = Slow()
    agent, ctx = agent_of(slow, asks("one"), say("wait")), RunContext(session_id="s")
    await agent.run("x", ctx)
    ctx.tasks["b1"] = "sleep"
    began = asyncio.get_running_loop().time()

    async def background(_: RunContext) -> list[BackgroundTask]:
        ended = asyncio.get_running_loop().time() - began > 0.4
        return [
            BackgroundTask(BackgroundType.HOST, "c-one", agent.host_tasks.state(ctx, "c-one"), "docs_report"),
            BackgroundTask(BackgroundType.BASH, "b1", TaskStatus.DONE if ended else TaskStatus.RUNNING, "sleep"),
        ]

    monkeypatch.setattr(agent, "background", background)
    slow.doors["one"].set()
    seen = [(task.id, task.state) async for task in BackgroundWatcher(agent).watch(ctx)]
    assert seen == [("c-one", TaskStatus.DONE), ("b1", TaskStatus.DONE)]
    await agent.close()


async def test_closing_the_server_keeps_the_trace_of_a_call_it_cuts(tmp_path):
    slow = Slow()
    agent = agent_of(slow, asks("one"), say("wait"), middlewares=[TracingMiddleware(tracer_provider=TracerProvider())])
    served = AgentServer(agent, SQLiteSessionStore(tmp_path / "s.db"))
    served.start()
    talk = await served.open("s1")
    served.send(talk, "the report")
    assert talk.job is not None
    await asyncio.wait_for(talk.job, 5)
    await served.close()
    with closing(sqlite3.connect(tmp_path / "s.db")) as db:
        assert "background docs_report" in "\n".join(db.iterdump())
