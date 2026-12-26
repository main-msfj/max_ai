"""TracingMiddleware turns a run into an OpenTelemetry trace Langfuse understands."""

from __future__ import annotations

import asyncio
import json
import typing as t

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from max_ai.agents import Agent
from max_ai.base.memory import Facts
from max_ai.base.middleware import CoreMiddleware, ModelCall
from max_ai.capabilities.mcp import HTTPServerConfig
from max_ai.capabilities.memory import LocalMemory
from max_ai.capabilities.middleware import TracingMiddleware, configure_langfuse
from max_ai.capabilities.tools.function_as_tool import FunctionAsTool
from max_ai.capabilities.tools.spawn_agent import SpawnAgentTool
from max_ai.core import event_type as events
from max_ai.core.harness.permission import AgentPolicy, Judge, JudgeVerdict, UserPermissions
from max_ai.core.messages import AssistantMessage, ToolCall, UserMessage
from max_ai.core.model.llm import ModelConfig
from max_ai.core.retry import RetryPolicy
from max_ai.core.tool.dispatcher import NO_ONE
from max_ai.errors.client import ClientError
from max_ai.types.completions import Usage
from max_ai.types.connection import ConnectionProblem
from max_ai.types.permission import PermissionMode
from max_ai.types.run_context import RunContext
from max_ai.types.summary import Summary
from max_ai.types.tools import ToolApprovalMode

from .fakes import FakeClient, call, get_weather, say, weather_agent

INPUT, OUTPUT = "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"


@pytest.fixture
def exporter() -> InMemorySpanExporter:
    return InMemorySpanExporter()


def traced_agent(client: FakeClient, exporter: InMemorySpanExporter, **options) -> Agent:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return weather_agent(client, TracingMiddleware(tracer_provider=provider, **options))


async def run(agent: Agent, text: str = "clima en Lima"):
    return await agent.run(text, RunContext(user_id="ana", session_id="chat-1"))


def by_name(exporter: InMemorySpanExporter) -> dict[str, list]:
    spans: dict[str, list] = {}
    for span in exporter.get_finished_spans():
        spans.setdefault(span.name, []).append(span)
    return spans


async def test_a_turn_is_one_trace_with_model_and_tool_spans(exporter):
    prices = ModelConfig(input_cost_per_mtok=2.0, output_cost_per_mtok=10.0)
    await run(traced_agent(FakeClient(call("Lima"), say("24 grados"), config=prices), exporter))
    spans = by_name(exporter)
    root = spans["invoke_agent weather"][0]
    chats, tool = spans["chat fake-model"], spans["execute_tool get_weather"][0]

    assert len(chats) == 2
    assert {s.context.trace_id for s in exporter.get_finished_spans()} == {root.context.trace_id}
    assert all(s.parent.span_id == root.context.span_id for s in [*chats, tool])

    assert root.attributes["user.id"] == "ana" and root.attributes["session.id"] == "chat-1"
    assert root.attributes["langfuse.observation.type"] == "agent"
    assert root.attributes["langfuse.trace.input"] == "clima en Lima"
    assert root.attributes["langfuse.trace.output"] == "24 grados"
    assert root.attributes["max_ai.finish_reason"] == "stop"

    first = chats[0].attributes
    assert first["langfuse.observation.type"] == "generation"
    assert (first["gen_ai.request.model"], first["gen_ai.response.model"]) == ("fake-model", "fake-model-2026")
    assert (first["gen_ai.usage.input_tokens"], first["gen_ai.usage.output_tokens"]) == (1000, 100)
    assert json.loads(first["langfuse.observation.output"]) == {
        "tool_calls": [{"name": "get_weather", "arguments": {"city": "Lima"}}]}
    assert json.loads(first["langfuse.observation.cost_details"])["total"] == pytest.approx(0.003)

    assert json.loads(tool.attributes["gen_ai.tool.call.arguments"]) == {"city": "Lima"}
    assert json.loads(tool.attributes["gen_ai.tool.call.result"])["temp_c"] == 24


async def test_failed_tools_and_crashed_turns_are_marked_as_errors(exporter):
    await run(traced_agent(FakeClient(call("Atlantis"), say("no sé")), exporter))
    tool = by_name(exporter)["execute_tool get_weather"][0]
    assert tool.status.status_code == StatusCode.ERROR

    exporter.clear()
    with pytest.raises(Exception, match="provider down"):
        await run(traced_agent(FakeClient(fail=1), exporter))
    spans = by_name(exporter)
    assert spans["chat fake-model"][0].status.status_code == StatusCode.ERROR
    root = spans["invoke_agent weather"][0]  # still ended, with the error
    assert root.status.status_code == StatusCode.ERROR and root.events[0].name == "exception"


async def test_content_can_be_left_out(exporter):
    await run(traced_agent(FakeClient(call("Lima"), say("24 grados")), exporter, capture_content=False))
    for span in exporter.get_finished_spans():
        keys = set(span.attributes)
        assert not keys & {"langfuse.trace.input", "langfuse.observation.input", "langfuse.observation.output",
                           "gen_ai.tool.call.arguments", "gen_ai.tool.call.result"}
    assert by_name(exporter)["chat fake-model"][0].attributes["gen_ai.usage.input_tokens"] == 1000


def test_tracing_config_travels_with_the_agent():
    back = TracingMiddleware.deserialize(TracingMiddleware(capture_content=False).serialize())
    assert back.capture_content is False


def test_configure_langfuse_needs_keys_and_builds_the_exporter(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    with pytest.raises(ValueError, match="LANGFUSE_PUBLIC_KEY"):
        configure_langfuse(set_global=False)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-1")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-2")
    monkeypatch.setenv("LANGFUSE_HOST", "http://localhost:3000/")
    provider = configure_langfuse(set_global=False)
    exporter = provider._active_span_processor._span_processors[0].span_exporter
    assert exporter._endpoint == "http://localhost:3000/api/public/otel/v1/traces"
    assert exporter._headers["Authorization"].startswith("Basic ")
    provider.shutdown()


async def test_a_turn_a_middleware_stopped_is_a_warning_not_an_error(exporter):
    from max_ai.capabilities.middleware import BudgetMiddleware

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing = TracingMiddleware(tracer_provider=provider)
    agent = weather_agent(FakeClient(say("uno")), tracing, BudgetMiddleware(max_model_calls=1))
    ctx = RunContext(user_id="ana", session_id="chat-1")
    await agent.run("hola", ctx)
    await agent.run(None, ctx)  # goes on with the budget already used up
    turn = by_name(exporter)["invoke_agent weather"][-1]
    assert turn.status.status_code is not StatusCode.ERROR and not turn.events
    assert turn.attributes["langfuse.observation.level"] == "WARNING"
    assert turn.attributes["max_ai.finish_reason"] == "budget_exceeded"


async def test_every_model_and_tool_span_says_the_step_of_the_loop_it_belongs_to(exporter):
    agent = traced_agent(FakeClient(call("Lima"), call("Cusco"), say("24 y 15 grados")), exporter)
    await run(agent)
    spans = sorted(exporter.get_finished_spans(), key=lambda span: span.start_time)
    steps = [(span.name.split()[0], span.attributes.get("max_ai.step")) for span in spans]
    # A tool is of the step of the model call that asked for it; the turn has none.
    assert steps == [
        ("invoke_agent", None), ("chat", 1), ("execute_tool", 1), ("chat", 2), ("execute_tool", 2), ("chat", 3),
    ]


async def test_a_streamed_model_call_says_how_long_the_first_piece_took(exporter):
    agent = traced_agent(FakeClient(say("24 grados")), exporter)
    async for _ in agent.run_stream("clima en Lima", RunContext(user_id="ana", session_id="chat-1")):
        pass
    streamed = by_name(exporter)["chat fake-model"][0].attributes
    assert streamed["max_ai.time_to_first_token_ms"] >= 0
    assert streamed["langfuse.observation.completion_start_time"].endswith("+00:00")  # what Langfuse reads
    # Without a stream there is no first piece: the span says nothing of it.
    exporter.clear()
    await run(traced_agent(FakeClient(say("24 grados")), exporter))
    assert "max_ai.time_to_first_token_ms" not in by_name(exporter)["chat fake-model"][0].attributes


async def test_a_turn_stopped_from_outside_is_cancelled_not_an_error(exporter):
    class Slow(FakeClient):
        async def complete(self, messages, tools, output_format):  # type: ignore[override]
            await asyncio.sleep(30)

    # The model is waited for; whoever runs the turn stops it.
    turn = asyncio.create_task(run(traced_agent(Slow(), exporter)))
    await asyncio.sleep(0.2)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    spans = by_name(exporter)
    for span in (spans["chat fake-model"][0], spans["invoke_agent weather"][0]):
        assert span.attributes["max_ai.cancelled"] is True
        assert span.status.status_code != StatusCode.ERROR and not span.events


async def test_a_model_span_says_the_tools_it_was_given_the_format_asked_and_what_the_cache_read(exporter):
    from pydantic import BaseModel

    from max_ai.types.completions import LLMResponse, Usage

    class Weather(BaseModel):
        temp_c: int

    class Cached(FakeClient):
        async def complete(self, messages, tools, output_format):  # type: ignore[override]
            answer = await super().complete(messages, tools, output_format)
            usage = Usage(tokens_input=1000, tokens_output=100, tokens_cached=800)
            return LLMResponse(message=answer.message, usage=usage, model=answer.model, finish_reason="stop")

    agent = traced_agent(Cached(say("24 grados"), say('{"temp_c": 24}')), exporter)
    agent.output_format = Weather
    await run(agent)
    # The answer is asked with the tools; then the same answer in the format, with none.
    chat, formatted = (span.attributes for span in by_name(exporter)["chat fake-model"])
    assert "get_weather" in chat["max_ai.request.tool_names"]
    assert "max_ai.request.output_format" not in chat
    assert formatted["max_ai.request.output_format"] == "Weather"
    assert "max_ai.request.tool_names" not in formatted
    # The cached ones are part of the input, not added to it.
    assert (chat["gen_ai.usage.input_tokens"], chat["gen_ai.usage.cache_read.input_tokens"]) == (1000, 800)
    # A call with nothing read from the cache does not say zero.
    exporter.clear()
    await run(traced_agent(FakeClient(say("24 grados")), exporter))
    plain = by_name(exporter)["chat fake-model"][0].attributes
    assert "gen_ai.usage.cache_read.input_tokens" not in plain and "max_ai.request.output_format" not in plain


async def test_a_compaction_is_a_span_of_the_turn_that_lasts_what_it_took(exporter):
    from max_ai.core.event_type import CompactionEvent
    from max_ai.types.completions import Usage

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing = TracingMiddleware(tracer_provider=provider)

    async def turn():
        yield CompactionEvent(
            source="loop", strategy="SummaryCompaction", changed=True, tokens_before=9000,
            tokens_after=1200, kept_message_count=4, removed=12, summary="Goal:\nbuild fizz",
            usage=Usage(tokens_input=700, tokens_output=90), duration_ms=1500,
        )
        yield CompactionEvent(
            source="loop", strategy="SummaryCompaction", changed=True, removed=3, summary_failed=True,
        )

    async for _ in tracing.turn(RunContext(user_id="ana", session_id="chat-1"), turn):
        pass
    spans = by_name(exporter)
    root, (done, lost) = spans["invoke_agent agent"][0], spans["compaction SummaryCompaction"]
    assert done.parent.span_id == root.context.span_id
    assert (done.end_time - done.start_time) == 1_500_000_000
    assert done.attributes["max_ai.compaction.tokens_before"] == 9000
    assert done.attributes["max_ai.compaction.removed"] == 12
    # Its tokens are on the chat that wrote the summary: here they would count twice.
    assert INPUT not in done.attributes and OUTPUT not in done.attributes
    assert done.attributes["langfuse.observation.output"] == "Goal:\nbuild fizz"
    # Messages that left with no summary are an error to look at.
    assert lost.status.status_code == StatusCode.ERROR and done.status.status_code != StatusCode.ERROR


async def test_what_happens_at_one_moment_of_a_turn_is_a_span_with_no_length_shown_as_an_event(exporter):
    from max_ai.core.event_type import (
        LoopNoticeEvent,
        ModelRetryEvent,
        ModelStreamChunkEvent,
        ReasoningIterationEvent,
        ToolApprovalEvent,
        ToolAutoApprovalEvent,
        UserInputRequestEvent,
    )

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing = TracingMiddleware(tracer_provider=provider)

    async def turn():
        yield ReasoningIterationEvent(source="loop", iteration=2, max_iterations=9)
        yield ModelRetryEvent(source="loop", attempt=1, max_attempts=3, delay=2.5, reason="rate_limit")
        yield LoopNoticeEvent(source="loop", kind="near_limit", message="Two calls are left.")
        yield ToolApprovalEvent(
            source="t", tool_call_id="c1", tool_name="bash", parameters={"command": "ls"},
            reason_for_approval="asks",
        )
        yield ToolAutoApprovalEvent(source="t", tool_call_id="c2", tool_name="read_file")  # said on the call
        yield UserInputRequestEvent(source="t", tool_name="ask_user", tool_call_id="c3")
        yield ModelStreamChunkEvent(source="loop", chunk="hola")  # not a moment to keep

    async for _ in tracing.turn(RunContext(user_id="ana", session_id="chat-1"), turn):
        pass
    spans = by_name(exporter)
    root = spans.pop("invoke_agent agent")[0]
    assert set(spans) == {
        "model_retry", "loop_notice", "tool_approval", "user_input_request",
    }
    for (moment,) in spans.values():
        assert moment.parent.span_id == root.context.span_id and moment.start_time == moment.end_time
        assert moment.attributes["langfuse.observation.type"] == "event"
        assert moment.attributes["max_ai.step"] == 2 and moment.attributes["session.id"] == "chat-1"
        assert moment.attributes["langfuse.observation.metadata.step"] == 2
    retry = spans["model_retry"][0].attributes
    assert (retry["max_ai.retry.attempt"], retry["max_ai.retry.reason"]) == (1, "rate_limit")
    assert spans["loop_notice"][0].attributes["langfuse.observation.output"] == "Two calls are left."
    asked = spans["tool_approval"][0].attributes
    assert (asked["gen_ai.tool.name"], asked["gen_ai.tool.call.id"]) == ("bash", "c1")
    # What the call was given is on the tool's own span, not repeated here.
    assert not any("command" in str(value) for value in asked.values())


async def test_the_text_of_a_moment_is_left_out_when_content_is(exporter):
    from max_ai.core.event_type import LoopNoticeEvent, ToolApprovalEvent

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing = TracingMiddleware(tracer_provider=provider, capture_content=False)

    async def turn():
        yield LoopNoticeEvent(source="loop", kind="task_ended", message="Task 1 ended: cat secrets.txt …")
        yield ToolApprovalEvent(
            source="t", tool_call_id="c1", tool_name="bash", parameters={"command": "ls"},
            reason_for_approval="rm -rf build is dangerous",
        )

    async for _ in tracing.turn(RunContext(user_id="ana", session_id="chat-1"), turn):
        pass
    spans = by_name(exporter)
    # What kind of moment it was stays; what it said does not.
    assert spans["loop_notice"][0].attributes["max_ai.notice.kind"] == "task_ended"
    assert "langfuse.observation.output" not in spans["loop_notice"][0].attributes
    assert "max_ai.approval.reason" not in spans["tool_approval"][0].attributes


async def test_what_the_person_decided_is_on_the_tool_span_and_a_no_is_not_an_error(exporter):
    # 1. Approved after a while: the span of the call that ran says how long the person took.
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing = TracingMiddleware(tracer_provider=provider)
    asking = weather_agent(FakeClient(call("Lima"), say("24 grados")), tracing, ask=True)
    ctx = RunContext(user_id="ana", session_id="chat-1")
    await asking.run("clima en Lima", ctx)
    await asyncio.sleep(0.2)
    await asking.approve(ctx, "c-Lima")
    await asking.run(None, ctx)
    waiting, ran = by_name(exporter)["execute_tool get_weather"]
    assert "max_ai.approval.waited_ms" not in waiting.attributes  # nobody had decided yet
    assert ran.attributes["max_ai.tool.status"] == "approved"
    assert ran.attributes["max_ai.approval.by"] == "user" and "max_ai.approval.by" not in waiting.attributes
    assert 200 <= ran.attributes["max_ai.approval.waited_ms"] < 5000

    # 2. Rejected: said with the person's reason, as a warning and not as a failed tool.
    exporter.clear()
    asking = weather_agent(FakeClient(call("Lima"), say("entendido")), tracing, ask=True)
    ctx = RunContext(user_id="ana", session_id="chat-2")
    await asking.run("clima en Lima", ctx)
    ctx.tool_state.records["c-Lima"].reject("not now")
    await asking.run(None, ctx)
    _, refused = by_name(exporter)["execute_tool get_weather"]
    assert refused.attributes["max_ai.tool.status"] == "rejected"
    assert refused.attributes["max_ai.approval.reason"] == "not now"
    assert refused.status.status_code != StatusCode.ERROR
    assert refused.attributes["langfuse.observation.level"] == "WARNING"
    assert refused.attributes["gen_ai.tool.call.result"]

    # 3. A call approved by itself says nothing of a person.
    exporter.clear()
    await run(traced_agent(FakeClient(call("Lima"), say("24 grados")), exporter))
    auto = by_name(exporter)["execute_tool get_weather"][0].attributes
    assert "max_ai.approval.waited_ms" not in auto and "max_ai.approval.reason" not in auto
    assert auto["max_ai.approval.by"] == "tool"


async def test_the_spans_of_a_turn_are_kept_in_a_file_and_read_back_by_conversation(tmp_path):
    from max_ai.capabilities.middleware.span_store import SQLiteSpanExporter

    # 1. Nobody set a provider up: the middleware makes its own for the file.
    kept = SQLiteSpanExporter(tmp_path / "deep" / "sessions.db")
    tracing = TracingMiddleware()
    writer = tracing.export_to(kept)
    agent = weather_agent(FakeClient(call("Lima"), say("24 grados"), say("otra vez")), tracing)
    await agent.run("clima en Lima", RunContext(user_id="ana", session_id="chat-1"))
    await agent.run("y ahora", RunContext(user_id="ana", session_id="chat-2"))
    writer.force_flush()

    # 2. The turns of one conversation only, and every span of a turn in order.
    (turn,) = kept.turns("ana", "chat-1")
    assert turn.name == "invoke_agent weather" and turn.parent_id is None
    assert turn.attributes["langfuse.trace.input"] == "clima en Lima"
    spans = kept.spans(turn.trace_id)
    names = [span.name for span in spans]
    assert names[0] == "invoke_agent weather" and names.count("chat fake-model") == 2
    assert "execute_tool get_weather" in names and "tool_auto_approval" not in names
    assert all(span.parent_id == turn.span_id for span in spans[1:])
    tool = next(span for span in spans if span.name.startswith("execute_tool"))
    assert tool.attributes["max_ai.step"] == 1 and tool.ended_ns >= tool.started_ns
    assert kept.turns("ana", "nobody") == [] and kept.turns("luis", "chat-1") == []
    writer.shutdown()


def spawns(*tasks: str) -> AssistantMessage:
    """The model starts one subagent for each task, all in one reply."""
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id=f"s-{n}", tool_name=SpawnAgentTool.TOOL_NAME, parameters={"description": "helps", "task": task})
        for n, task in enumerate(tasks)
    ])


def with_subagents(
    client: FakeClient, exporter: InMemorySpanExporter, *others: CoreMiddleware, **options,
) -> Agent:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tools = [FunctionAsTool(get_weather, approval_mode=ToolApprovalMode.AUTO_APPROVED), SpawnAgentTool()]
    return Agent("weather", "Tells the weather.", "Be brief.", client, toolset=tools,
                 middlewares=[TracingMiddleware(tracer_provider=provider, **options), *others])


def tree(exporter: InMemorySpanExporter) -> list[str]:
    """Each span as a line, under its parent, in the order they started."""
    spans = sorted(exporter.get_finished_spans(), key=lambda span: span.start_time or 0)
    depth: dict[int, int] = {}
    lines = []
    for span in spans:
        parent = span.parent.span_id if span.parent else None
        depth[span.context.span_id] = depth[parent] + 1 if parent in depth else 0
        lines.append("  " * depth[span.context.span_id] + span.name)
    return lines


async def test_a_subagent_s_calls_hang_under_the_call_that_started_it(exporter):
    client = FakeClient(spawns("weather in Lima"), call("Lima"), say("24 in Lima"), say("24 grados"))
    await run(with_subagents(client, exporter))
    spans = by_name(exporter)
    root, spawn = spans["invoke_agent weather"][0], spans["execute_tool spawn_agent"][0]
    # 1. One trace for the whole turn.
    assert {s.context.trace_id for s in exporter.get_finished_spans()} == {root.context.trace_id}
    # 2. The parent's two model calls and its call under the turn; the subagent's under its call.
    chats = spans["chat fake-model"]
    assert spawn.parent.span_id == root.context.span_id
    assert sum(c.parent.span_id == root.context.span_id for c in chats) == 2
    assert sum(c.parent.span_id == spawn.context.span_id for c in chats) == 2
    assert spans["execute_tool get_weather"][0].parent.span_id == spawn.context.span_id
    assert tree(exporter) == [
        "invoke_agent weather",
        "  chat fake-model",
        "  execute_tool spawn_agent",
        "    chat fake-model",
        "    execute_tool get_weather",
        "    chat fake-model",
        "  chat fake-model",
    ]


async def test_subagents_at_once_each_hang_under_their_own_call(exporter):
    client = FakeClient(spawns("one", "two"), say("did it"), say("did it too"), say("done"))
    await run(with_subagents(client, exporter))
    spans = by_name(exporter)
    calls = {s.context.span_id for s in spans["execute_tool spawn_agent"]}
    root = spans["invoke_agent weather"][0].context.span_id
    # Each call has exactly one model call of its subagent under it.
    parents = [c.parent.span_id for c in spans["chat fake-model"] if c.parent.span_id != root]
    assert len(calls) == 2 and sorted(parents) == sorted(calls)


async def test_no_text_of_a_subagent_is_kept_when_content_is_left_out(exporter):
    weather = AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="w-1", tool_name="get_weather", parameters={"city": "secret city"})
    ])
    client = FakeClient(spawns("secret task"), weather, say("secret answer"), say("secret reply"))
    await run(with_subagents(client, exporter, capture_content=False), "secret question")
    spans = by_name(exporter)
    assert len(spans["chat fake-model"]) == 4 and spans["execute_tool get_weather"]
    # The task, the prompts, the arguments, the results and the answers: none of them.
    for span in exporter.get_finished_spans():
        assert not any("secret" in str(value) for value in span.attributes.values())


@pytest.mark.parametrize(("sure", "verdict"), [(0.97, "judge: safe (0.97)"), (0.4, "judge: not sure (0.40)")])
async def test_what_the_judge_said_is_on_the_call(exporter, monkeypatch, sure, verdict):
    class Fixed(Judge):
        async def safe(self, request, tool, description, parameters, files=None):  # type: ignore[override]
            return JudgeVerdict(safe=sure, usage=Usage(tokens_input=420, tokens_output=1))

    monkeypatch.setattr(Judge, "configured", classmethod(lambda cls: Fixed("m")))
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    client = FakeClient(spawns("weather in Lima"), call("Lima"), say("24"), call("Lima"), say("24 grados"))
    policy = AgentPolicy(permission=UserPermissions(mode=PermissionMode.AUTO))
    agent = Agent("weather", "Tells the weather.", "Be brief.", client, policy=policy,
                  toolset=[FunctionAsTool(get_weather), SpawnAgentTool()],
                  middlewares=[TracingMiddleware(tracer_provider=provider)])
    ctx = RunContext(user_id="ana", session_id="chat-1")
    await agent.run("clima en Lima", ctx)
    of_subagent, of_parent = by_name(exporter)["execute_tool get_weather"]
    assert of_parent.attributes["max_ai.approval.reason"] == verdict
    # Not sure: the user is asked; a subagent has nobody to ask, and is told so instead.
    assert of_subagent.attributes["max_ai.approval.reason"] == (verdict if sure > 0.9 else NO_ONE)
    assert of_parent.attributes.get("max_ai.approval.by") == ("judge" if sure > 0.9 else None)
    # The judge is a step of its own under each call: what it read, what it said, how long it took.
    judges = by_name(exporter)["judge m"]
    assert [j.parent.span_id for j in judges] == [of_subagent.context.span_id, of_parent.context.span_id]
    for judge in judges:
        assert "Lima" in judge.attributes["langfuse.observation.input"]
        assert judge.attributes["langfuse.observation.output"] == verdict
        assert judge.attributes["max_ai.judge.safe"] == sure and judge.end_time >= judge.start_time
        assert (judge.attributes[INPUT], judge.attributes[OUTPUT]) == (420, 1)
    # A person says yes later: the judge is not asked, nor traced, again.
    if sure < 0.9:
        await agent.approve(ctx, "c-Lima")
        await agent.run(None, ctx)
        assert len(by_name(exporter)["judge m"]) == 2
        assert by_name(exporter)["execute_tool get_weather"][-1].attributes["max_ai.approval.by"] == "user"


async def cut_after(pieces: int, text: str, exporter: InMemorySpanExporter, **options):
    """What is on the span of a streamed answer that is cut after so many pieces."""
    exporter.clear()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    client = FakeClient(say(text))
    asked = ModelCall(messages=[], tools=[], output_format=None, model="fake-model")
    stream = TracingMiddleware(tracer_provider=provider, **options).stream(
        RunContext(user_id="ana", session_id="chat-1"), asked, lambda given: client.complete_stream([], [], None),
    )
    for _ in range(pieces):
        await anext(stream)
    await stream.aclose()
    return by_name(exporter)["chat fake-model"][0].attributes


async def test_what_was_cut_says_how_it_ended_and_what_it_had_said(exporter):
    # 1. A tool that failed: its error is the output too.
    await run(traced_agent(FakeClient(call("Atlantis"), say("no sé")), exporter))
    assert "unknown city" in by_name(exporter)["execute_tool get_weather"][0].attributes["gen_ai.tool.call.result"]

    # 2. A streamed answer cut after its first piece.
    exporter.clear()
    cut = await cut_after(1, "24 grados", exporter)
    assert cut["langfuse.observation.output"] == "24 \n[cancelled]" and cut["max_ai.cancelled"]
    # A long one is shortened, and still says how it ended.
    cut = await cut_after(60, "a" * 300, exporter, max_content_chars=100)
    assert cut["langfuse.observation.output"] == "a" * 100 + "…\n[cancelled]"
    # With no content kept, only that it was cancelled.
    cut = await cut_after(1, "24 grados", exporter, capture_content=False)
    assert "langfuse.observation.output" not in cut and cut["max_ai.cancelled"]

    # 3. A tool stopped while it ran.
    exporter.clear()

    async def slow(city: str) -> str:
        """Takes long."""
        await asyncio.sleep(30)
        return city

    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    asks = AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="s-1", tool_name="slow", parameters={"city": "Lima"})
    ])
    agent = Agent("weather", "Tells the weather.", "Be brief.", FakeClient(asks),
                  toolset=[FunctionAsTool(slow, approval_mode=ToolApprovalMode.AUTO_APPROVED)],
                  middlewares=[TracingMiddleware(tracer_provider=provider)])
    task = asyncio.create_task(run(agent))
    await asyncio.sleep(0.3)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    (span,) = by_name(exporter)["execute_tool slow"]
    stopped = span.attributes
    assert stopped["langfuse.observation.output"] == "[cancelled]" and stopped["max_ai.approval.by"] == "tool"
    # Stopped is not failed, also when the tool answers the cancel with a result (Python 3.12).
    assert stopped["max_ai.cancelled"] and span.status.status_code is not StatusCode.ERROR


async def test_the_error_of_a_tool_is_left_out_when_content_is(exporter):
    await run(traced_agent(FakeClient(call("Atlantis"), say("no sé")), exporter, capture_content=False))
    tool = by_name(exporter)["execute_tool get_weather"][0]
    assert tool.status.status_code == StatusCode.ERROR and tool.status.description == "tool failed"
    assert "gen_ai.tool.call.result" not in tool.attributes


# -------- EVERYTHING IS TRACED, AND THE TOKENS ADD UP -----------------------------------
def paths(exporter: InMemorySpanExporter) -> list[str]:
    """Each span with all its parents, sorted: two that start at once have no order."""
    finished: list[t.Any] = list(exporter.get_finished_spans())
    spans = {span.context.span_id: span for span in finished}

    def path(span: t.Any) -> str:
        above = spans.get(span.parent.span_id) if span.parent else None
        return f"{path(above)} > {span.name}" if above else span.name

    return sorted(path(span) for span in spans.values())


def adds_up(exporter: InMemorySpanExporter) -> tuple[int, int]:
    """The tokens of the only turn, after checking they are the sum of its model calls."""
    spans: list[t.Any] = list(exporter.get_finished_spans())
    (root,) = [span for span in spans if span.parent is None]
    paid = [span.attributes for span in spans if INPUT in span.attributes and span is not root]
    total = root.attributes[INPUT], root.attributes[OUTPUT]
    assert total == (sum(one[INPUT] for one in paid), sum(one[OUTPUT] for one in paid))
    return total


NOTICE = events.LoopNoticeEvent(source="loop", kind="near_limit", message="Two calls are left.")
ASKED = {"source": "t", "tool_call_id": "c1", "tool_name": "bash", "parameters": {}}
TRACED: list[events.CoreEvent] = [
    NOTICE,
    events.SubagentEvent(source="t", tool_call_id="s-0", event=NOTICE),
    events.ModelRetryEvent(source="loop", attempt=1, max_attempts=3, delay=0, reason="rate_limit"),
    events.CompactionEvent(source="loop", strategy="SummaryCompaction", changed=True),
    events.ToolApprovalEvent(**ASKED),
    events.UserInputRequestEvent(**ASKED),
    events.ConnectionErrorEvent(source="a", kind="mcp", name="github", problem=ConnectionProblem.NOT_REACHED),
    events.ReasoningIterationEvent(source="loop", iteration=2, max_iterations=9),
    events.ReasoningCompleteEvent(source="loop", finish_reason="stop", total_iterations=2),
]
NOT_TRACED: dict[type[events.CoreEvent], str] = {
    events.ModelCallEvent: "the chat span has what the model was sent",
    events.ModelResponseEvent: "the chat span has the answer and its tokens",
    events.ModelStreamChunkEvent: "the chat span has the whole answer",
    events.CompactionStartEvent: "the compaction span has its start",
    events.ToolCallEvent: "the execute_tool span has the call",
    events.ToolCallResponseEvent: "the execute_tool span has the result",
    events.ToolAutoApprovalEvent: "the execute_tool span says who let it run",
    events.TodosEvent: "the execute_tool span of the todos tool has the list",
    events.MCPProgressEvent: "only for the screen: the execute_tool span says how long it took",
    events.FatalErrorEvent: "the span of the turn, or of the spawn_agent call, ends as an error",
}


def concrete(kind: type[events.CoreEvent]) -> set[type[events.CoreEvent]]:
    """Every event class of the harness that is really given out."""
    own = set() if kind.__dict__.get("__abstract__") or kind.__module__ != events.__name__ else {kind}
    return own.union(*(concrete(child) for child in kind.__subclasses__()))


def test_every_event_is_traced_or_says_why_not():
    # A new event class fails here until someone decides which one it is.
    traced = {type(event) for event in TRACED}
    assert traced | set(NOT_TRACED) == concrete(events.CoreEvent) and not traced & set(NOT_TRACED)


@pytest.mark.parametrize("event", TRACED, ids=lambda event: type(event).__name__)
async def test_an_event_that_is_traced_changes_the_trace(exporter, event):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing = TracingMiddleware(tracer_provider=provider)
    ctx = RunContext(user_id="ana", session_id="chat-1")

    async def traced(*given: events.CoreEvent) -> list[tuple[str, dict]]:
        async def turn():
            for one in given:
                yield one

        exporter.clear()
        async for _ in tracing.turn(ctx, turn):
            pass
        return [(span.name, dict(span.attributes)) for span in exporter.get_finished_spans()]

    # The notice after it shows what only the next spans carry: the step.
    assert await traced(event, NOTICE) != await traced(NOTICE)


class Busy(FakeClient):
    """Answers the summary and the memory too, and its first call for Lima takes too long once."""

    slow = True

    async def complete(self, messages, tools, output_format):  # type: ignore[override]
        if output_format is Summary:
            self.replies.insert(0, say(Summary(goal="a trip").model_dump_json()))
        elif output_format is Facts:
            self.replies.insert(0, say('{"facts": []}'))
        elif self.slow and "weather in Lima" in str(messages):
            self.slow = False
            raise ClientError.request_timeout(30)
        return await super().complete(messages, tools, output_format)


def small_window(*replies: AssistantMessage) -> Busy:
    """A client whose window fills soon, that tries again at once."""
    client = Busy(*replies, config=ModelConfig(max_context_window=40_000, max_output_tokens=4_000))
    client.retry = RetryPolicy(base_delay=0, rate_limit_delay=0)
    return client


async def test_a_whole_turn_is_in_its_trace_and_its_tokens_are_all_its_calls(exporter, monkeypatch, tmp_path):
    class Sure(Judge):
        async def safe(self, request, tool, description, parameters, files=None):  # type: ignore[override]
            return JudgeVerdict(safe=0.97, usage=Usage(tokens_input=420, tokens_output=1))

    monkeypatch.setattr(Judge, "configured", classmethod(lambda cls: Sure("m")))
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    client = small_window(spawns("weather in Lima"), call("Lima"), say("24 in Lima"), call("Cusco"), say("24 grados"))
    agent = Agent(
        "weather", "Tells the weather.", "Be brief.", client, memory=LocalMemory(str(tmp_path)),
        policy=AgentPolicy(permission=UserPermissions(mode=PermissionMode.AUTO)),
        toolset=[FunctionAsTool(get_weather), SpawnAgentTool()],
        mcp=[HTTPServerConfig(server_id="github", url="http://127.0.0.1:9/mcp")],  # nobody listens there
        middlewares=[TracingMiddleware(tracer_provider=provider)],
    )
    # A conversation too long for the window: the turn starts with a compaction.
    ctx = RunContext(user_id="ana", session_id="chat-1")
    for n in range(12):
        ctx.messages += [UserMessage(source="ana", content=f"q{n} " + "uno dos tres " * 900), say(f"a{n}")]
    await agent.run("clima en Lima", ctx)
    await agent.close()

    # 1. The whole tree. The subagent does not say again that the server is down.
    root, spawn = "invoke_agent weather", "invoke_agent weather > execute_tool spawn_agent"
    assert paths(exporter) == sorted([
        root,
        f"{root} > connection_error",
        f"{root} > loop_notice",
        f"{root} > compaction SummaryCompaction",
        *[f"{root} > chat fake-model"] * 5,  # the summary, the memory and its own three
        spawn,
        *[f"{spawn} > chat fake-model"] * 2,
        f"{spawn} > loop_notice",  # its model is told too that the server is down
        f"{spawn} > model_retry",
        f"{spawn} > execute_tool get_weather",
        f"{spawn} > execute_tool get_weather > judge m",
        f"{root} > execute_tool get_weather",
        f"{root} > execute_tool get_weather > judge m",
    ])
    # 2. The tokens: seven calls of the model and two of the judge.
    assert adds_up(exporter) == (7 * 1000 + 2 * 420, 7 * 100 + 2 * 1)
    # 3. What is not connected, as the user reads it.
    (down,) = by_name(exporter)["connection_error"]
    said = down.attributes
    assert (said["max_ai.connection.kind"], said["max_ai.connection.name"]) == ("mcp", "github")
    assert said["max_ai.connection.problem"] == "not_reached" and said["langfuse.observation.level"] == "WARNING"
    assert said["langfuse.observation.output"].startswith("MCP server github is not connected")
    # 4. What happened in the subagent has the run of the subagent, and no step of the parent.
    retry = by_name(exporter)["model_retry"][0].attributes
    inner = next(s for s in by_name(exporter)["execute_tool get_weather"] if s.parent.span_id != down.parent.span_id)
    assert retry["max_ai.run_id"] == inner.attributes["max_ai.run_id"] != ctx.run_id
    assert "max_ai.step" not in retry


async def test_a_compaction_of_a_subagent_hangs_under_its_call(exporter):
    # The subagent says so much that its window fills; its parent's never does.
    long = [
        AssistantMessage(source="llm", content="uno dos tres " * 900, tool_calls=call(f"City {n}").tool_calls)
        for n in range(12)
    ]
    client = small_window(spawns("look at the weather"), *long, say("24 in Lima"), say("24 grados"))
    await run(with_subagents(client, exporter))
    spans = by_name(exporter)
    (spawn,), compactions = spans["execute_tool spawn_agent"], spans["compaction SummaryCompaction"]
    inner = spans["execute_tool get_weather"][0]
    assert compactions
    for compaction in compactions:
        assert compaction.parent.span_id == spawn.context.span_id
        assert compaction.attributes["max_ai.run_id"] == inner.attributes["max_ai.run_id"]
    adds_up(exporter)


async def test_what_only_a_subagent_could_not_reach_is_told_under_its_call(exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracing = TracingMiddleware(tracer_provider=provider, capture_content=False)

    def down(name: str) -> events.ConnectionErrorEvent:
        return events.ConnectionErrorEvent(source="a", kind="mcp", name=name, problem=ConnectionProblem.NOT_REACHED)

    async def turn():
        yield down("github")
        for name in ("github", "jira"):
            yield events.SubagentEvent(source="t", tool_call_id="s-0", event=down(name))

    async for _ in tracing.turn(RunContext(user_id="ana", session_id="chat-1"), turn):
        pass
    told = by_name(exporter)["connection_error"]
    assert [span.attributes["max_ai.connection.name"] for span in told] == ["github", "jira"]
    # The run of that subagent is not known here: the parent's is not given as its own.
    assert "max_ai.run_id" in told[0].attributes and "max_ai.run_id" not in told[1].attributes
    assert all("langfuse.observation.output" not in span.attributes for span in told)


async def test_turns_at_once_do_not_mix_their_tokens_nor_their_subagents(exporter):
    class TwoUsers(FakeClient):
        """Each turn starts two subagents, with the same call ids; the calls of "big" cost
        ten times more, and one of its subagents fails once."""

        failed = False

        async def complete(self, messages, tools, output_format):  # type: ignore[override]
            await asyncio.sleep(0.01)  # the turns go one step each
            text = str(messages)
            size = "big" if any(f"big {what}" in text for what in ("task", "one", "two")) else "small"
            if "Task:\\nbig two" in text and not self.failed:
                self.failed = True
                raise ClientError.request_timeout(30)
            started = "You are a subagent" in text or any(m["role"] == "tool" for m in messages)
            self.replies.insert(0, say(f"{size} done") if started else spawns(f"{size} one", f"{size} two"))
            answer = await super().complete(messages, tools, output_format)
            answer.usage.tokens_input = 10_000 if size == "big" else 1_000
            return answer

    client = TwoUsers()
    client.retry = RetryPolicy(base_delay=0, rate_limit_delay=0)
    agent = with_subagents(client, exporter)
    await asyncio.gather(*(
        agent.run(f"{size} task", RunContext(user_id=size, session_id="chat-1")) for size in ("big", "small")
    ))
    # 1. Two calls of its own and one of each subagent.
    spans = by_name(exporter)
    used = {root.attributes["user.id"]: root.attributes[INPUT] for root in spans["invoke_agent weather"]}
    assert used == {"big": 40_000, "small": 4_000}
    # 2. The call that failed is under the call of its own turn: the other one's has the same id.
    (retry,) = spans["model_retry"]
    (spawn,) = [s for s in spans["execute_tool spawn_agent"] if "big two" in s.attributes["gen_ai.tool.call.arguments"]]
    assert retry.parent.span_id == spawn.context.span_id


@pytest.mark.parametrize("end", ["stopped", "error", "cancelled"])
async def test_a_turn_that_is_cut_keeps_what_was_used_until_then(exporter, end):
    class Cut(FakeClient):
        """Cancelled in the subagent's second call; the error, once it has answered."""

        async def complete(self, messages, tools, output_format):  # type: ignore[override]
            if self.calls == 2 and end == "cancelled":
                await asyncio.sleep(30)
            if self.calls == 3 and end == "error":
                raise RuntimeError("provider down")
            return await super().complete(messages, tools, output_format)

    class Stops(CoreMiddleware):
        """Ends the turn once the subagent has answered."""

        async def turn(self, ctx, call_next):
            async for event in call_next():
                if end == "stopped" and isinstance(event, events.ToolCallResponseEvent):
                    raise self.stop("enough")
                yield event

    client = Cut(spawns("weather in Lima"), call("Lima"), say("24 in Lima"), say("24 grados"))
    agent = with_subagents(client, exporter, Stops())
    turn = asyncio.create_task(run(agent))
    if end == "cancelled":
        await asyncio.sleep(0.5)
        turn.cancel()
    (ended,) = await asyncio.gather(turn, return_exceptions=True)
    assert isinstance(ended, BaseException) == (end != "stopped")
    answered = 2 if end == "cancelled" else 3
    assert adds_up(exporter) == (answered * 1000, answered * 100)
