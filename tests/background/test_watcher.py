"""A host is told by the watcher when a background task ends."""

from __future__ import annotations

import asyncio

import pytest

from max_ai.agents import Agent
from max_ai.background import BackgroundTask, BackgroundType, BackgroundWatcher
from max_ai.base.sandbox import TaskStatus
from max_ai.capabilities.mcp import MCPClientManager
from max_ai.capabilities.mcp.task import MCPTask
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
    monkeypatch.setattr(setting, "harness_task_seconds", 3)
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


async def told(agent, ctx) -> list[BackgroundTask]:
    return [task async for task in BackgroundWatcher(agent).watch(ctx)]


def test_each_wait_is_twice_the_one_before_up_to_the_cap_and_the_last_look_is_past_the_task_time(monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 5)
    monkeypatch.setattr(setting, "harness_task_watch_max_seconds", 30)
    monkeypatch.setattr(setting, "harness_task_seconds", 240)
    waits = BackgroundWatcher.waits()
    assert waits == [5, 10, 20, 30, 30, 30, 30, 30, 30, 30]
    # The last look is after the task time, the one before it is not.
    assert sum(waits) >= 240 > sum(waits[:-1])
    # A first wait set over the cap is the cap.
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 60)
    assert BackgroundWatcher.waits()[0] == 30


def test_what_is_expected_is_every_kind_of_task_the_conversation_waits_for():
    ctx = RunContext(user_id="u", session_id="s1")
    assert BackgroundWatcher.expected(ctx) == set()
    ctx.tasks["1"] = "sleep 1"
    ctx.mcp_tasks["m1"] = {"task_id": "m1"}
    ctx.a2a_tasks["a1"] = {"task_id": "a1"}
    assert BackgroundWatcher.expected(ctx) == {
        (BackgroundType.BASH, "1"), (BackgroundType.MCP, "m1"), (BackgroundType.A2A, "a1"),
    }


async def test_nothing_is_watched_when_no_task_is_expected(started):
    agent, _, client = started
    assert await asyncio.wait_for(told(agent, RunContext(user_id="u", session_id="s2")), 1) == []
    assert client.calls == 0


async def test_a_task_that_ended_is_given_out_once_and_the_turn_tells_the_model(started):
    agent, ctx, client = started
    # The watcher only looks: the task is still expected, and no model was called.
    ended = BackgroundTask(BackgroundType.BASH, "1", TaskStatus.DONE, "sleep 1; echo finished")
    assert await asyncio.wait_for(told(agent, ctx), 5) == [ended]
    assert ctx.tasks and client.calls == 0
    # The turn tells the model how it ended.
    events = [event async for event in agent.tell_background(ctx)]
    assert events and client.calls == 1 and ctx.tasks == {}
    texts = [m.text() for m in ctx.messages if isinstance(m, UserMessage)]
    assert any("Background task 1: done, exit code 0." in text and "finished" in text for text in texts)
    # Told already: no second turn.
    assert [event async for event in agent.tell_background(ctx)] == [] and client.calls == 1


async def test_one_still_running_at_the_last_look_is_said_and_nobody_asks_again(started, monkeypatch):
    agent, ctx, client = started
    monkeypatch.setattr(setting, "harness_task_seconds", 0.5)
    running = BackgroundTask(BackgroundType.BASH, "1", TaskStatus.RUNNING, "sleep 1; echo finished")
    assert await asyncio.wait_for(told(agent, ctx), 2) == [running]
    assert client.calls == 0


async def test_an_mcp_task_that_ended_is_given_out_and_stays_for_the_turn(started, monkeypatch):
    agent, _, _ = started
    task = MCPTask(task_id="t1", server_id="srv", tool_name="build")

    async def collect(self, ctx, keep=False):
        assert keep
        return [(task, None)]

    monkeypatch.setattr(MCPClientManager, "collect_tasks", collect)
    ctx = RunContext(user_id="u", session_id="s3", mcp_tasks={"t1": task.model_dump()})
    lost = BackgroundTask(BackgroundType.MCP, "t1", TaskStatus.LOST, "build")
    assert (await asyncio.wait_for(told(agent, ctx), 5))[0] == lost
    assert "t1" in ctx.mcp_tasks


async def test_nothing_is_given_out_over_a_call_that_waits_for_the_user(started):
    agent, ctx, client = started
    ctx.tool_state.add(ToolCallRecord(
        id="a", tool_name="bash", parameters={"command": "rm x", "description": "d"}))
    assert ctx.tool_state.records["a"].is_pending_approval
    assert await asyncio.wait_for(told(agent, ctx), 5) == [] and client.calls == 0


async def test_a_closed_agent_is_not_asked(started):
    agent, ctx, _ = started
    await agent.close()
    assert await agent.background(ctx) == []


async def test_a_host_stops_a_task_and_it_stays_expected_for_the_next_turn(started, monkeypatch):
    agent, ctx, client = started
    # 1. Bash's: stopped in the sandbox, still in the context.
    (task,) = await agent.background(ctx)
    await agent.stop_background(ctx, task)
    (after,) = await agent.background(ctx)
    assert after.state is TaskStatus.STOPPED and ctx.tasks and client.calls == 0
    # 2. An MCP server's: the server is asked to cancel it.
    cancelled: list[str] = []

    async def cancel(self, ctx, task_id):
        cancelled.append(task_id)

    monkeypatch.setattr(MCPClientManager, "cancel_task", cancel)
    await agent.stop_background(ctx, BackgroundTask(BackgroundType.MCP, "t1", TaskStatus.RUNNING, "build"))
    assert cancelled == ["t1"]
