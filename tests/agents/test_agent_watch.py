"""An idle agent is told by itself when a background task ends."""

from __future__ import annotations

import asyncio

import pytest

from max_ai.agents import Agent
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.bash import BashTool
from max_ai.config import setting
from max_ai.core.messages import UserMessage
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord
from tests.middleware.fakes import FakeClient, say


@pytest.fixture
async def started(tmp_path, monkeypatch):
    """An agent whose conversation expects one background task, ``sleep 1``."""
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.05)
    (tmp_path / "work").mkdir()
    client = FakeClient(say("the task ended"))
    agent = Agent("a", "d", "i", client, toolset=[BashTool()],
                  sandbox=LocalSandbox(str(tmp_path / "work")))
    ctx = RunContext(user_id="u", session_id="s1")
    box = await agent._sandbox(ctx)
    task_id = await box.start_task("s1", "sleep 1; echo finished", str(tmp_path))
    ctx.tasks[task_id] = "sleep 1; echo finished"
    yield agent, ctx, client
    await agent.close()


async def events_of(agent, ctx) -> list:
    return [event async for event in agent.watch_tasks(ctx)]


async def test_nothing_is_watched_when_no_task_is_expected(started):
    agent, _, client = started
    assert await asyncio.wait_for(events_of(agent, RunContext(user_id="u", session_id="s2")), 1) == []
    assert client.calls == 0


async def test_the_model_is_told_when_the_task_ends_with_nobody_writing(started):
    agent, ctx, client = started
    watching = asyncio.create_task(events_of(agent, ctx))
    # While it runs nothing happens: no turn, no model call.
    await asyncio.sleep(0.4)
    assert not watching.done() and client.calls == 0
    # It ends: one turn, and the model reads how it ended.
    events = await asyncio.wait_for(watching, 5)
    assert events and client.calls == 1 and ctx.tasks == {}
    told = [m.text() for m in ctx.messages if isinstance(m, UserMessage)]
    assert any("Background task 1: done, exit code 0." in text and "finished" in text for text in told)
    assert ctx.messages[-1].text() == "the task ended"


async def test_a_task_another_turn_already_told_does_not_start_a_turn(started):
    agent, ctx, client = started
    await asyncio.sleep(1.3)  # the task has ended
    # Another turn of the session is running: the watch waits for it.
    async with agent._lock(ctx):
        watching = asyncio.create_task(events_of(agent, ctx))
        await asyncio.sleep(0.3)
        assert not watching.done()
        ctx.tasks.clear()  # that turn told the model
    assert await asyncio.wait_for(watching, 2) == [] and client.calls == 0


async def test_no_turn_starts_over_a_call_that_waits_for_the_user(started):
    agent, ctx, client = started
    ctx.tool_state.add(ToolCallRecord(
        id="a", tool_name="bash", parameters={"command": "rm x", "description": "d"}))
    assert ctx.tool_state.records["a"].is_pending_approval
    watching = asyncio.create_task(events_of(agent, ctx))
    await asyncio.sleep(1.6)
    assert not watching.done() and client.calls == 0
    watching.cancel()


async def test_closing_the_agent_ends_the_watch(started):
    agent, ctx, client = started
    watching = asyncio.create_task(events_of(agent, ctx))
    await asyncio.sleep(0.2)
    await asyncio.wait_for(agent.close(), 5)
    assert await asyncio.wait_for(watching, 2) == [] and client.calls == 0

