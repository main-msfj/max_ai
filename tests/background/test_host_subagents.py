"""A subagent goes on after its turn: the user talks to the agent meanwhile."""

from __future__ import annotations

import asyncio

import pytest

from max_ai.agents import Agent
from max_ai.background import BackgroundWatcher
from max_ai.base.sandbox import TaskStatus
from max_ai.capabilities.middleware import TracingMiddleware
from max_ai.capabilities.middleware.budget import BudgetMiddleware, Price
from max_ai.capabilities.quota_store import LocalQuotaStore
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.capabilities.tools.filesystem import WriteFileTool
from max_ai.capabilities.tools.spawn_agent import SpawnAgentTool
from max_ai.config import setting
from max_ai.core.cancellation import CancellationToken
from max_ai.core.harness.permission import AgentPolicy, UserPermissions
from max_ai.core.messages import AssistantMessage, ToolCall
from max_ai.interface.server import AgentServer
from max_ai.types.permission import PermissionMode
from max_ai.types.run_context import RunContext
from tests.middleware.fakes import FakeClient, say

SPAWN = SpawnAgentTool.TOOL_NAME


def spawns(*tasks: str) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id=f"s-{task}", tool_name=SPAWN, parameters={"description": task, "task": task}) for task in tasks
    ])


class Team(FakeClient):
    """The agent answers the next reply; each subagent answers when its door opens."""

    def __init__(self, *replies: AssistantMessage, writes: bool = False) -> None:
        super().__init__(*replies)
        self.doors: dict[str, asyncio.Event] = {}
        self.writes = writes  # each subagent writes a file before it answers

    async def complete(self, messages, tools, output_format):  # type: ignore[override]
        sent = str(messages)
        if "You are a subagent" not in sent:
            return await super().complete(messages, tools, output_format)
        name = sent.split("Task:\\n")[1].split("'")[0].split('"')[0]
        await self.doors.setdefault(name, asyncio.Event()).wait()
        wrote = "tool_call_id" in sent
        self.replies.insert(0, say(f"{name} is done") if wrote or not self.writes else AssistantMessage(
            source="llm", content="", tool_calls=[
                ToolCall(id="w", tool_name="write_file", parameters={"path": f"{name}.txt", "content": "x"})]))
        return await super().complete(messages, tools, output_format)

    async def started(self, *names: str) -> None:
        async with asyncio.timeout(5):
            while not set(names) <= set(self.doors):
                await asyncio.sleep(0.01)


def told(ctx: RunContext) -> list[str]:
    return [m.text() for m in ctx.messages if m.role == "user" and "[harness]" in m.text()]


async def sent(client: Team, ctx: RunContext, *names: str, **more) -> Agent:
    """An agent whose turn is over and whose subagents go on."""
    agent = Agent("a", "d", "i", client, toolset=[SpawnAgentTool()], **more)
    turn = asyncio.create_task(agent.run("go", ctx))
    await client.started(*names)
    agent.send_to_background(ctx, commands=False)
    await asyncio.wait_for(turn, 5)
    return agent


async def tell(agent: Agent, ctx: RunContext):
    from max_ai.base.loop import LoopState
    state = LoopState()
    assert [event async for event in agent.tell_background(ctx, state=state)]
    return state


@pytest.fixture(autouse=True)
def soon(monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.05)


async def test_nobody_writes_and_the_turn_waits_as_always():
    client, ctx = Team(spawns("one"), say("end")), RunContext(user_id="u", session_id="s")
    agent = Agent("a", "d", "i", client, toolset=[SpawnAgentTool()])
    turn = asyncio.create_task(agent.run("go", ctx))
    await client.started("one")
    await asyncio.sleep(0.3)
    assert not turn.done()
    client.doors["one"].set()
    assert (await asyncio.wait_for(turn, 5)).text == "end" and ctx.host_tasks == {} and told(ctx) == []
    await agent.close()


async def test_the_user_writes_and_each_subagent_is_told_by_its_name_when_it_ends(tmp_path):
    client = Team(spawns("docs", "code"), say("they work"), say("docs ended"), say("code ended"))
    agent = Agent("a", "d", "i", client, toolset=[SpawnAgentTool()])
    served = AgentServer(agent, SQLiteSessionStore(tmp_path / "s.db"))
    talk = await served.open("s1")
    served.send(talk, "go")
    await client.started("docs", "code")
    # 1. The agent answers now, and both go on.
    served.send(talk, "how is it going?")
    assert talk.job is not None
    await asyncio.wait_for(talk.job, 5)
    assert talk.ctx.messages[-1].text() == "they work" and set(talk.ctx.host_tasks) == {"s-docs", "s-code"}
    # 2. The second ends first; each starts its own turn.
    for name, answer in (("code", "docs ended"), ("docs", "code ended")):
        client.doors[name].set()
        async with asyncio.timeout(5):
            while talk.busy or talk.ctx.messages[-1].text() != answer:
                await asyncio.sleep(0.02)
        assert f"{SPAWN} ({name}) ended" in told(talk.ctx)[-1] and f"{name} is done" in told(talk.ctx)[-1]
    assert talk.ctx.host_tasks == {} and agent._subagents == {}
    await served.close()


async def test_what_it_spends_is_charged_at_once_and_counted_in_the_turn_that_tells_it(tmp_path):
    budget = BudgetMiddleware(0.1, {"fake-model": Price(input=1, output=1)}, LocalQuotaStore(tmp_path / "quota.db"))
    client, ctx = Team(spawns("one"), say("w"), say("told")), RunContext(user_id="u", session_id="s")
    agent = await sent(client, ctx, "one", middlewares=[budget, TracingMiddleware()])
    before = await budget.used("u")
    client.doors["one"].set()
    await agent.host_tasks.wait(ctx, 5)
    # 1. The budget has it before anyone is told.
    after = await budget.used("u")
    assert all(after[period].percent > before[period].percent for period in after)
    # 2. Its call and the one that tells it: 1,000 tokens each.
    assert (await tell(agent, ctx)).usage.tokens_input == 2000
    await agent.close()


async def test_the_fourth_of_a_user_does_not_start_and_the_model_reads_why():
    client = Team(spawns("a", "b", "c"), say("w"), spawns("d"), say("later"), say("x"))
    ctx = RunContext(user_id="u", session_id="s")
    agent = await sent(client, ctx, "a", "b", "c")
    # 1. Those in the background count, also from another conversation of the user.
    other = RunContext(user_id="u", session_id="other")
    await asyncio.wait_for(agent.run("one more", other), 5)
    (answer,) = [m.text() for m in other.messages if m.role == "tool"]
    assert "did not start: 3 already work" in answer and "d" not in client.doors
    # 2. MCP calls have their own limit: these three take none of its places.
    assert not any(held.mcp for held in agent.host_tasks._held.values())
    await agent.close()
    assert agent._subagents == {}


async def test_esc_stops_only_the_one_that_is_waited_for():
    client, ctx = Team(spawns("one"), say("w"), spawns("two")), RunContext(user_id="u", session_id="s")
    agent, token = await sent(client, ctx, "one"), CancellationToken()
    turn = asyncio.create_task(agent.run("again", ctx, cancellation=token))
    await client.started("two")
    token.cancel()
    assert (await asyncio.wait_for(turn, 5)).finish_reason == "cancelled"
    assert [key[2] for key in agent._subagents] == ["s-one"]
    await agent.close()


async def test_one_stopped_in_the_background_tells_what_it_did_and_starts_no_turn(tmp_path):
    client = Team(spawns("one"), say("w"), say("ok"))
    agent = Agent("a", "d", "i", client, toolset=[SpawnAgentTool()])
    served = AgentServer(agent, SQLiteSessionStore(tmp_path / "s.db"))
    talk = await served.open("s1")
    served.send(talk, "go")
    await client.started("one")
    served.send(talk, "hi")
    assert talk.job is not None
    await asyncio.wait_for(talk.job, 5)
    assert served.stop_subagent(talk, "s-one")
    await asyncio.sleep(0.4)
    assert not talk.busy and talk.ctx.messages[-1].text() == "w" and agent._subagents == {}
    # The next message tells the model.
    served.send(talk, "and?")
    assert talk.job is not None
    await asyncio.wait_for(talk.job, 5)
    assert SpawnAgentTool.STOPPED_BY_USER in told(talk.ctx)[-1]
    await served.close()


async def test_it_is_cut_at_its_own_time_in_the_background_too(monkeypatch):
    monkeypatch.setattr(setting, "harness_subagent_seconds", 0.5)
    client, ctx = Team(spawns("one"), say("w"), say("ok")), RunContext(user_id="u", session_id="s")
    agent = await sent(client, ctx, "one")
    assert [task.state async for task in BackgroundWatcher(agent).watch(ctx)] == [TaskStatus.DONE]
    await tell(agent, ctx)
    assert "cut at its timeout" in told(ctx)[-1]
    await agent.close()


async def test_the_sandbox_is_the_users_while_a_subagent_works_after_the_turn(tmp_path):
    (tmp_path / "work").mkdir()
    client = Team(spawns("one"), say("w"), say("ok"), writes=True)
    ctx = RunContext(user_id="u", session_id="s")
    agent = Agent("a", "d", "i", client, toolset=[SpawnAgentTool(), WriteFileTool()],
                  sandbox=LocalSandbox(str(tmp_path / "work")),
                  policy=AgentPolicy(permission=UserPermissions(mode=PermissionMode.ALWAYS_APPROVE)))
    turn = asyncio.create_task(agent.run("go", ctx))
    await client.started("one")
    agent.send_to_background(ctx, commands=False)
    await asyncio.wait_for(turn, 5)
    # 1. No turn runs and its time passed: it is not closed under the subagent.
    box = await agent._sandbox(ctx)
    agent._used["u"] = -10_000
    await agent._release_idle()
    assert agent._boxes.get("u") is box and agent._turns("u") == 1
    # 2. What it wrote is in the session's list when it ends, and its idle time counts from there.
    client.doors["one"].set()
    await agent.host_tasks.wait(ctx, 5)
    assert ctx.workspace_files is not None and any("one.txt" in file for file in ctx.workspace_files)
    assert agent._used["u"] > 0 and agent._turns("u") == 0
    # 3. Nobody works any more: now it is.
    agent._used["u"] = -10_000
    await agent._release_idle()
    assert agent._boxes == {}
    await agent.close()


async def test_closing_the_program_cuts_it_and_the_conversation_is_told():
    client, ctx = Team(spawns("one"), say("w")), RunContext(user_id="u", session_id="s")
    agent = await sent(client, ctx, "one")
    saved = ctx.model_dump_json()
    await asyncio.wait_for(agent.close(), 5)
    again, back = Agent("a", "d", "i", FakeClient(say("ok"))), RunContext.model_validate_json(saved)
    await tell(again, back)
    assert f"{SPAWN} (one) was cut when the program closed" in told(back)[-1]
    await again.close()


async def test_what_it_left_running_is_watched_by_the_conversation_that_was_opened_again(tmp_path):
    (tmp_path / "work").mkdir()
    client, ctx = Team(spawns("one"), say("w"), say("ok")), RunContext(user_id="u", session_id="s")
    agent = await sent(client, ctx, "one", sandbox=LocalSandbox(str(tmp_path / "work")))
    box = await agent._sandbox(ctx)
    assert box is not None
    task_id = await box.start_task("s", "sleep 30", str(tmp_path))
    hear = agent.host_tasks.leave

    def leave(parent, call_id, child, used):
        child.tasks[task_id] = "sleep 30"  # as if its bash had left it
        return hear(parent, call_id, child, used)

    agent.host_tasks.leave = leave  # type: ignore[method-assign]
    # 1. The user leaves and comes back, and one more task of bash runs meanwhile.
    back = RunContext.model_validate_json(ctx.model_dump_json())
    other = await box.start_task("s", "sleep 31", str(tmp_path))
    back.tasks[other] = "sleep 31"
    client.doors["one"].set()
    await agent.host_tasks.wait(back, 5)
    # 2. It left that one just after bash's were looked at: the look does not have it.
    look = box.tasks

    async def looked(*args, **more):
        return [task for task in await look(*args, **more) if task.id != task_id]

    box.tasks = looked  # type: ignore[method-assign]
    # 3. Told once, and what it left is expected there: not said to be lost.
    await tell(agent, back)
    assert set(back.tasks) == {task_id, other} and ctx.tasks == {}
    assert "no longer in the sandbox" not in "".join(told(back))
    await agent.close()


async def test_stopping_one_that_just_ended_does_not_silence_its_answer(tmp_path):
    client = Team(spawns("one"), say("w"), say("told"))
    agent = Agent("a", "d", "i", client, toolset=[SpawnAgentTool()])
    served = AgentServer(agent, SQLiteSessionStore(tmp_path / "s.db"))
    talk = await served.open("s1")
    served.send(talk, "go")
    await client.started("one")
    served.send(talk, "hi")
    assert talk.job is not None
    await asyncio.wait_for(talk.job, 5)
    # It ends and, before anyone is told, the user presses stop: too late.
    client.doors["one"].set()
    while agent.host_tasks.state(talk.ctx, "s-one") is TaskStatus.RUNNING:
        await asyncio.sleep(0)
    assert not served.stop_subagent(talk, "s-one")
    async with asyncio.timeout(5):
        while talk.busy or talk.ctx.messages[-1].text() != "told":
            await asyncio.sleep(0.02)
    await served.close()


async def test_two_with_the_same_description_are_told_apart():
    first, second = (ToolCall(id=f"s-{task}", tool_name=SPAWN, parameters={"description": "docs", "task": task})
                     for task in ("one", "two"))
    client = Team(AssistantMessage(source="llm", content="", tool_calls=[first, second]), say("w"), say("ok"))
    ctx = RunContext(user_id="u", session_id="s")
    agent = await sent(client, ctx, "one", "two")
    assert ctx.host_tasks == {"s-one": f"{SPAWN} (docs)", "s-two": f"{SPAWN} (docs) #2"}
    client.doors["two"].set()
    await agent.host_tasks.wait(ctx, 5)
    await tell(agent, ctx)
    assert f"{SPAWN} (docs) #2 ended" in told(ctx)[-1] and "two is done" in told(ctx)[-1]
    await agent.close()
