"""spawn_agent: the agent gives one task to a subagent, a copy of itself with an
empty conversation, and gets its last message as the tool's result."""

from __future__ import annotations

import asyncio
import time

import pytest
from pydantic import ValidationError

from max_ai.agents import Agent
from max_ai.base.tools import ToolContext
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.ask_user import AskUserTool
from max_ai.capabilities.tools.filesystem import WriteFileTool
from max_ai.capabilities.tools.function_as_tool import FunctionAsTool
from max_ai.capabilities.tools.spawn_agent import SpawnAgentTool
from max_ai.capabilities.tools.todos import WriteTodosTool
from max_ai.config import setting
from max_ai.core.cancellation import CancellationToken
from max_ai.core.event_type import ReasoningCompleteEvent, SubagentEvent, ToolCallEvent
from max_ai.core.harness.hook import HarnessLoopHook
from max_ai.core.harness.permission import AgentPolicy, Judge, JudgeVerdict, UserPermissions
from max_ai.core.messages import AssistantMessage, ToolCall
from max_ai.core.tool.dispatcher import NO_ONE
from max_ai.types.permission import PermissionMode
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord
from max_ai.types.tools import ToolApprovalMode
from tests.middleware.fakes import FakeClient, get_weather, say

SPAWN = SpawnAgentTool.TOOL_NAME
RAN: list[str] = []  # the tools that really ran


def asks(tool: str, **parameters: object) -> AssistantMessage:
    if tool == SPAWN:
        parameters = {"description": "helps", **parameters}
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


async def test_the_subagent_starts_empty_and_its_answer_is_the_result():
    # The parent asks for a subagent, the subagent answers, the parent answers.
    client = Seen(asks(SPAWN, task="count the files"), say("there are 7"), say("7 files"))
    one, ctx = Agent("a", "d", "i", client, toolset=[SpawnAgentTool()]), RunContext(user_id="u", session_id="s")
    state = await one.run("how many files? the secret word is banana", ctx)
    assert state.text == "7 files" and "there are 7" in result_of(ctx)
    # The subagent saw its task and nothing of the parent's conversation.
    parent, subagent = client.sent[0], client.sent[1]
    assert "count the files" in subagent[0] and "banana" not in subagent[0]
    # Only the parent is offered the tool that starts subagents.
    assert SPAWN in parent[1] and SPAWN not in subagent[1]
    # The subagent's messages never enter the parent's conversation.
    assert [m.role for m in ctx.messages] == ["user", "assistant", "tool", "assistant"]


def danger() -> str:
    """Needs approval."""
    RAN.append("danger")
    return "done"


def with_danger(client: FakeClient, policy: AgentPolicy | None = None) -> Agent:
    tools = [SpawnAgentTool(), FunctionAsTool(danger, approval_mode=ToolApprovalMode.ASK_APPROVED)]
    return Agent("a", "d", "i", client, toolset=tools, policy=policy)


async def test_what_would_ask_is_denied_to_the_subagent_and_it_goes_on():
    RAN.clear()
    # The subagent calls a tool that needs approval, is told no, and answers.
    client = Seen(asks(SPAWN, task="do it"), asks("danger"), say("I could not: denied"), say("it could not"))
    ctx = RunContext(user_id="u", session_id="s")
    state = await with_danger(client).run("go", ctx)
    assert state.text == "it could not" and state.finish_reason == "stop" and not RAN
    # The subagent was told why, finished, and its answer is the result.
    assert NO_ONE in client.sent[2][0] and "I could not: denied" in result_of(ctx)
    # Nothing waits for the user in the parent's conversation.
    assert all(record.is_consumed for record in ctx.tool_state.records.values())


async def test_the_subagent_has_the_parents_mode():
    RAN.clear()
    client = FakeClient(asks(SPAWN, task="do it"), asks("danger"), say("did it"), say("done"))
    policy = AgentPolicy(permission=UserPermissions(mode=PermissionMode.ALWAYS_APPROVE))
    state = await with_danger(client, policy).run("go", RunContext(user_id="u", session_id="s"))
    assert state.text == "done" and RAN == ["danger"]


async def test_what_the_user_denies_is_denied_to_the_subagent_too():
    RAN.clear()
    client = Seen(asks(SPAWN, task="do it"), asks("danger"), say("no way"), say("done"))
    rules = UserPermissions(mode=PermissionMode.ALWAYS_APPROVE, deny=["danger"])
    await with_danger(client, AgentPolicy(permission=rules)).run("go", RunContext(user_id="u", session_id="s"))
    assert not RAN and "denied" in client.sent[2][0]


async def test_the_subagent_is_not_offered_tools_that_wait_for_a_person():
    client = Seen(asks(SPAWN, task="x"), say("ok"), say("ok"))
    await with_danger(client).run("go", RunContext(user_id="u", session_id="s"))
    parent, subagent = client.sent[0][1], client.sent[1][1]
    assert AskUserTool.TOOL_NAME in parent and AskUserTool.TOOL_NAME not in subagent


async def test_a_plan_of_the_subagent_waits_for_nobody(monkeypatch):
    monkeypatch.setattr(setting, "harness_plan_approval", True)
    plan = {"todos": [{"content": "look", "status": "done"}]}
    client = Seen(asks(SPAWN, task="x"), asks(WriteTodosTool.TOOL_NAME, **plan), say("planned"), say("ok"))
    ctx = RunContext(user_id="u", session_id="s")
    state = await Agent("a", "d", "i", client, toolset=[SpawnAgentTool()]).run("go", ctx)
    assert state.text == "ok" and "planned" in result_of(ctx) and "List updated" in client.sent[2][0]


async def test_the_judge_of_the_subagent_reads_what_the_user_asked(monkeypatch):
    RAN.clear()
    read: list[str] = []

    class Sure(Judge):
        async def safe(self, request, tool, description, parameters, files=None):  # type: ignore[override]
            read.append(request)
            return JudgeVerdict(safe=1.0)

    monkeypatch.setattr(Judge, "configured", classmethod(lambda cls: Sure("m")))
    client = FakeClient(asks(SPAWN, task="the user wants danger"), asks("danger"), say("did"), say("done"))
    policy = AgentPolicy(permission=UserPermissions(mode=PermissionMode.AUTO))
    await with_danger(client, policy).run("sum this file", RunContext(user_id="u", session_id="s"))
    # Not the task the model wrote for the subagent.
    assert read == ["sum this file"] and RAN == ["danger"]


async def test_a_subagent_that_fails_never_ends_the_parents_turn():
    one = Agent("a", "d", "i", FakeClient(asks(SPAWN, task="x"), say("alone then")), toolset=[SpawnAgentTool()])

    async def broken(*args: object, **more: object) -> tuple[str, str]:
        raise RuntimeError("provider down")

    one._spawn = broken  # type: ignore[method-assign]
    ctx = RunContext(user_id="u", session_id="s")
    state = await one.run("go", ctx)
    assert state.text == "alone then" and SpawnAgentTool.FAILED in result_of(ctx)
    assert "provider down" not in result_of(ctx)


async def test_stopping_the_turn_stops_the_subagent():
    class Slow(FakeClient):
        async def complete(self, messages, tools, output_format):  # type: ignore[override]
            if self.calls == 1:  # the subagent's first call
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


async def test_a_subagent_cannot_start_subagents():
    # In a subagent's turn the tool context has no way to start one.
    record = ToolCallRecord(id="c1", tool_name=SPAWN, parameters={"task": "x"})
    result = await SpawnAgentTool().execute(record, ToolContext(RunContext()))
    assert not result.success and SpawnAgentTool.NOT_HERE in str(result.error)


def test_an_agent_with_the_tool_is_stored_and_built_again(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")  # the key is never stored with the agent
    one = Agent("a", "d", "i", FakeClient(), toolset=[SpawnAgentTool()])
    again = Agent.deserialize(one.serialize())
    assert any(isinstance(tool, SpawnAgentTool) for tool in again.toolset)


def test_a_subagent_has_its_own_time_at_most_ten_minutes(monkeypatch):
    # Its own setting, not the one of a tool call.
    monkeypatch.setattr(setting, "harness_subagent_seconds", 500)
    assert SpawnAgentTool().timeout == 500 != setting.tool_timeout_seconds
    with pytest.raises(ValidationError):
        type(setting)(HARNESS_SUBAGENT_SECONDS=900)


async def test_what_the_subagent_does_is_told_under_the_parents_call():
    def look() -> str:
        """Looks."""
        return "seen"

    client = FakeClient(asks(SPAWN, task="look"), asks("look"), say("seen it"), say("done"))
    tools = [SpawnAgentTool(), FunctionAsTool(look, approval_mode=ToolApprovalMode.AUTO_APPROVED)]
    one = Agent("a", "d", "i", client, toolset=tools)
    events = [event async for event in one.run_stream_events("go", RunContext(user_id="u", session_id="s"))]
    told = [event for event in events if isinstance(event, SubagentEvent)]
    # Every one names the parent's call, and the subagent's own tool call is among them.
    assert told and {event.tool_call_id for event in told} == {f"c-{SPAWN}"}
    inside = [event.event for event in told]
    assert any(isinstance(event, ToolCallEvent) and event.tool_name == "look" for event in inside)
    # Nothing of the subagent goes out bare: the parent ran one tool and ended once.
    assert [event.tool_name for event in events if isinstance(event, ToolCallEvent)] == [SPAWN]
    assert len([event for event in events if isinstance(event, ReasoningCompleteEvent)]) == 1
    assert any(isinstance(event, ReasoningCompleteEvent) for event in inside)
    # As JSON the event inside keeps its own fields.
    call = next(event for event in told if isinstance(event.event, ToolCallEvent))
    assert call.model_dump(mode="json")["event"]["tool_name"] == "look"


async def test_what_a_subagent_spends_is_added_to_the_turn():
    # Two calls of the parent and two of the subagent: 1,000 in and 100 out each.
    client = FakeClient(asks(SPAWN, task="x"), asks("danger"), say("could not"), say("done"))
    state = await with_danger(client).run("go", RunContext(user_id="u", session_id="s"))
    assert state.usage.tokens_input == 4000 and state.usage.tokens_output == 400
    # Its model calls are not the parent's own: those count against the turn's limit.
    assert state.iteration == 2


def spawns(*tasks: str) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id=f"s-{task}", tool_name=SPAWN, parameters={"description": task, "task": task}) for task in tasks
    ])


class Busy:
    """A stand-in for ``Agent._spawn``: counts the subagents working at the same time."""

    def __init__(self) -> None:
        self.now = self.most = 0

    async def __call__(self, call_id: str, task: str, *more: object) -> tuple[str, str]:
        self.now += 1
        self.most = max(self.most, self.now)
        # The one asked first ends last: the answers must keep the order asked.
        await asyncio.sleep(0.3 if "one" in task else 0.1)
        self.now -= 1
        return "stop", f"did {task.rsplit(maxsplit=1)[-1]}"


async def together(monkeypatch, at_once: int) -> tuple[Busy, RunContext, float]:
    monkeypatch.setattr(setting, "harness_parallel_subagents", at_once)
    one = Agent("a", "d", "i", FakeClient(spawns("one", "two", "three"), say("done")), toolset=[SpawnAgentTool()])
    busy = one._spawn = Busy()  # type: ignore[method-assign]
    ctx, began = RunContext(user_id="u", session_id="s"), time.monotonic()
    assert (await one.run("go", ctx)).text == "done"
    return busy, ctx, time.monotonic() - began


async def test_subagents_started_in_one_reply_work_at_once(monkeypatch):
    busy, ctx, took = await together(monkeypatch, 3)
    # The three at the same time: as long as the slowest, not as their sum.
    assert busy.most == 3 and took < 0.45
    # Each answer is in its place, whoever ended first.
    answers = [m.text() for m in ctx.messages if m.role == "tool"]
    assert ["one" in answers[0], "two" in answers[1], "three" in answers[2]] == [True] * 3


async def test_no_more_subagents_work_at_once_than_the_setting_says(monkeypatch):
    busy, _, _ = await together(monkeypatch, 2)
    assert busy.most == 2


async def test_a_subagent_is_never_batched_with_a_read():
    def peek() -> str:
        """Reads."""
        return "seen"

    reads = FunctionAsTool(peek, approval_mode=ToolApprovalMode.AUTO_APPROVED, read_only=True)
    one = Agent("a", "d", "i", FakeClient(), toolset=[SpawnAgentTool(), reads])
    dispatcher = await one._dispatcher(await one._registry(), None, RunContext(), HarnessLoopHook())
    calls = [ToolCallRecord(id=str(n), tool_name=name, parameters={}) for n, name in enumerate(
        ["peek", "peek", SPAWN, SPAWN, "peek", SPAWN]
    )]
    assert [len(batch) for batch in dispatcher._batches(calls)] == [2, 2, 1, 1]


class TwoSubagents(FakeClient):
    """The parent starts two subagents: "one" never ends, "two" answers soon."""

    async def complete(self, messages, tools, output_format):  # type: ignore[override]
        sent = str(messages)
        if "Task:" not in sent:
            # The parent: first it starts them, then it answers with what came back.
            self.replies = [say("end") if "tool_call_id" in sent else spawns("one", "two")]
        elif "Task:\\none" in sent:
            await asyncio.sleep(30)
        else:
            await asyncio.sleep(0.3)
            self.replies = [say("two done")]
        return await super().complete(messages, tools, output_format)


async def test_one_subagent_is_stopped_and_the_others_and_the_turn_go_on():
    one, ctx = Agent("a", "d", "i", TwoSubagents(), toolset=[SpawnAgentTool()]), RunContext(user_id="u", session_id="s")
    turn = asyncio.create_task(one.run("go", ctx))
    await asyncio.sleep(0.15)
    # Only a subagent that works can be stopped, by the call that started it.
    assert not one.stop_subagent(ctx, "no-such-call")
    assert one.stop_subagent(ctx, "s-one")
    state = await asyncio.wait_for(turn, 5)
    assert state.finish_reason == "stop" and state.text == "end"
    first, second = [m.text() for m in ctx.messages if m.role == "tool"]
    assert SpawnAgentTool.STOPPED_BY_USER in first and "two done" in second
    # None is left as working, and it cannot be stopped twice.
    assert not one._subagents and not one.stop_subagent(ctx, "s-one")


async def test_a_subagent_needs_its_short_description():
    call = AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="c1", tool_name=SPAWN, parameters={"task": "x"})
    ])
    one, ctx = Agent("a", "d", "i", FakeClient(call, say("ok")), toolset=[SpawnAgentTool()]), RunContext()
    await one.run("go", ctx)
    assert "description" in result_of(ctx) and "Invalid parameters" in result_of(ctx)


class Slow(FakeClient):
    """The subagent's model never answers; the parent's does."""

    async def complete(self, messages, tools, output_format):  # type: ignore[override]
        sent = str(messages)
        if "Task:" in sent:
            await asyncio.sleep(30)
        self.replies = [say("end") if "tool_call_id" in sent else asks(SPAWN, task="wait")]
        return await super().complete(messages, tools, output_format)


async def test_a_subagent_is_cut_at_its_own_time_not_later(monkeypatch):
    monkeypatch.setattr(setting, "harness_subagent_seconds", 0.2)
    one, ctx = Agent("a", "d", "i", Slow(), toolset=[SpawnAgentTool()]), RunContext(user_id="u", session_id="s")
    started = time.monotonic()
    state = await one.run("go", ctx)
    # Cut at its limit, long before the dispatcher's net; the parent goes on.
    assert time.monotonic() - started < 5 and "timeout" in result_of(ctx)
    assert state.text == "end"


class Halfway(FakeClient):
    """The subagent runs one tool, starts one that never ends, and is cut there."""

    async def complete(self, messages, tools, output_format):  # type: ignore[override]
        sent = str(messages)
        if "Task:" not in sent:
            self.replies = [say("end") if "tool_call_id" in sent else asks(SPAWN, task="work")]
        else:
            step = asks("hang") if "tool_call_id" in sent else asks("quick", city="Lima")
            words = "" if "tool_call_id" in sent else "I look at Lima first"
            self.replies = [step.model_copy(update={"content": words})]
        return await super().complete(messages, tools, output_format)


def halfway() -> Agent:
    async def quick(city: str) -> str:
        """Quick."""
        return "24"

    async def hang() -> str:
        """Hangs."""
        await asyncio.sleep(30)
        return "never"

    tools = [FunctionAsTool(f, approval_mode=ToolApprovalMode.AUTO_APPROVED) for f in (quick, hang)]
    return Agent("a", "d", "i", Halfway(), toolset=[SpawnAgentTool(), *tools])


def tells_what_it_did(told: str) -> bool:
    return all(part in told for part in (
        'quick {"city": "Lima"} -> ok', "hang {} -> not finished", "Its last words: I look at Lima first",
    ))


async def test_a_subagent_cut_by_its_time_tells_what_it_did(monkeypatch):
    monkeypatch.setattr(setting, "harness_subagent_seconds", 0.5)
    ctx = RunContext(user_id="u", session_id="s")
    await halfway().run("go", ctx)
    assert "timeout of 0.5 seconds" in result_of(ctx) and tells_what_it_did(result_of(ctx))


async def test_a_subagent_that_fails_tells_what_it_did():
    class Down(FakeClient):
        async def complete(self, messages, tools, output_format):  # type: ignore[override]
            if self.calls == 2:  # the subagent's second call, after its tool
                self.calls += 1
                raise RuntimeError("provider down")
            return await super().complete(messages, tools, output_format)

    client = Down(asks(SPAWN, task="x"), asks("get_weather", city="Lima"), say("the rest is mine"))
    weather = FunctionAsTool(get_weather, approval_mode=ToolApprovalMode.AUTO_APPROVED)
    one = Agent("a", "d", "i", client, toolset=[SpawnAgentTool(), weather])
    ctx = RunContext(user_id="u", session_id="s")
    await one.run("go", ctx)
    told = result_of(ctx)
    assert SpawnAgentTool.FAILED in told and 'get_weather {"city": "Lima"} -> ok' in told
    assert "provider down" not in told


async def test_a_subagent_the_user_stops_tells_what_it_did():
    one, ctx = halfway(), RunContext(user_id="u", session_id="s")
    turn = asyncio.create_task(one.run("go", ctx))
    await asyncio.sleep(0.5)
    assert one.stop_subagent(ctx, f"c-{SPAWN}")
    await asyncio.wait_for(turn, 5)
    assert SpawnAgentTool.STOPPED_BY_USER in result_of(ctx) and tells_what_it_did(result_of(ctx))


def test_what_a_subagent_did_is_told_short():
    steps = {str(n): (f"call {n}", "ok") for n in range(50)}
    told = SpawnAgentTool._did(steps, "x" * 10_000)
    assert "50 tool calls; the last 20" in told and "call 49" in told and "call 29 " not in told
    assert len(told) < 3_000
    assert SpawnAgentTool._did({}, "") == "It had done nothing yet."


async def test_a_sandbox_only_the_subagent_used_is_looked_at_when_the_turn_ends(tmp_path):
    # The subagent writes a file; the parent itself never touches the sandbox.
    write = AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="w", tool_name="write_file", parameters={"path": "n.txt", "content": "hi"})
    ])
    client = FakeClient(asks(SPAWN, task="write it"), write, say("written"), say("done"))
    one = Agent("a", "d", "i", client, toolset=[SpawnAgentTool(), WriteFileTool()], sandbox=LocalSandbox(str(tmp_path)))
    ctx = RunContext(user_id="u", session_id="s")
    try:
        await one.run("go", ctx)
    finally:
        await one.close()
    # The turn's end saw the new file, as for a tool of the parent's own.
    assert "n.txt" in str(ctx.workspace_files)
