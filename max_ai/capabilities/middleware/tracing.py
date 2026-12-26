"""OpenTelemetry spans for a turn, its model calls and its tool calls.

    invoke_agent billing                 one trace per turn (user.id, session.id), all its tokens
    ├─ connection_error                  an MCP server, a remote agent or a key that is missing
    ├─ compaction SummaryCompaction      what left the window and the summary
    ├─ chat gpt-5                        the call that wrote the summary, and the memory's
    ├─ chat gpt-5                        model, tokens, cost, finish reason
    ├─ execute_tool bash                 arguments, result, errors, who let it run
    │  └─ judge jev-1.16                 what the judge read, its verdict and its tokens
    ├─ execute_tool spawn_agent          a subagent: all it does under it
    │  ├─ chat gpt-5
    │  ├─ model_retry                    a moment: retries, notices, approvals, questions
    │  └─ execute_tool get_weather
    └─ chat gpt-5

The tokens of the turn are the sum of its ``chat`` and ``judge`` spans, the
subagents' too, also when it was cut: what was used until then.

Attributes follow the OpenTelemetry GenAI conventions (``gen_ai.*``), so any
backend understands them, plus the ``langfuse.*`` ones Langfuse uses to show
agents, generations and tools. Spans go to the global tracer provider: set
one up with ``configure_langfuse()``, ``logfire.configure()`` or any OTLP
exporter. Without a provider, spans are no-ops and cost nothing.

An agent called over A2A is one call here: what it was told, what it answered
and its run (``sub_agent_id``). Served, it has a whole trace of its own, where
``source_id`` is the ``run_id`` of the agent that called it.

A turn that waits for a person (approval, question) ends its trace; the
next turn starts another with the same ``session.id``, so the backend
groups them.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import typing as t
from collections.abc import AsyncGenerator
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from pydantic import Field

from ...base.middleware import (
    CoreMiddleware,
    MiddlewareConfig,
    ModelCall,
    NextModel,
    NextStream,
    NextTool,
    NextTurn,
)
from ...core.event_type import (
    CompactionEvent,
    ConnectionErrorEvent,
    LoopNoticeEvent,
    ModelRetryEvent,
    ReasoningCompleteEvent,
    ReasoningIterationEvent,
    SubagentEvent,
    ToolApprovalEvent,
    UserInputRequestEvent,
)
from ...errors.middleware import StopRun
from ...types.completions import LLMChunk, LLMResponse, Usage
from ...types.tool_call import FailureReason, ToolCallStatus

if t.TYPE_CHECKING:
    from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
    from opentelemetry.sdk.trace.export import SpanExporter

    from ...core.event_type import CoreEvent
    from ...core.messages import AssistantMessage
    from ...core.model.llm import ModelConfig
    from ...types.run_context import RunContext
    from ...types.tool_call import JudgeCall, ToolCallRecord, ToolResult


class TracingConfig(MiddlewareConfig):
    """Configuration options for ``Tracing``."""
    capture_content: bool = Field(
        default=True, description="Record prompts, answers and tool data (may hold personal data).",
    )
    max_content_chars: int = Field(default=20_000, ge=100)


@dataclass
class _Turn:
    """What is kept of a turn while it runs."""

    span: Span
    step: int | None = None  # of the loop, where it is now
    used: Usage = field(default_factory=Usage)  # by all its model calls: its subagents' and the judge's too
    calls: dict[str, Span] = field(default_factory=dict[str, Span])  # its tool calls, by id
    runs: dict[str, str] = field(default_factory=dict[str, str])  # spawn_agent call → the run of its subagent
    told: set[tuple[str, str]] = field(default_factory=set[tuple[str, str]])  # what it said is not connected


class TracingMiddleware(CoreMiddleware):
    """Trace what the agent does with OpenTelemetry."""

    component_provider_override = "max_ai.capabilities.middleware.TracingMiddleware"
    component_schema = TracingConfig
    CANCELLED: t.ClassVar[tuple[FailureReason, ...]] = (
        FailureReason.CANCELLED_BEFORE_START, FailureReason.CANCELLED_DURING_EXECUTION,
    )

    def __init__(
        self,
        capture_content: bool = True,
        max_content_chars: int = 20_000,
        *,
        tracer_provider: TracerProvider | None = None,
    ) -> None:
        self.capture_content = capture_content
        self.max_content_chars = max_content_chars
        self.agent = "agent"  # set by the harness: the name the traces carry
        # Runtime only (not serialized): default is the global provider.
        self._provider = tracer_provider
        # Live spans can't be stored in the RunContext: they stay in this
        # process, keyed by run, and end with the turn.
        self._turns: dict[str, _Turn] = {}
        # The turn and its call that run now: how a subagent, with a run of its own, finds its turn.
        self._inside: ContextVar[tuple[_Turn, str] | None] = ContextVar("inside", default=None)

    def export_to(self, exporter: SpanExporter) -> SpanProcessor:
        """Send the spans to ``exporter`` too, besides wherever they already
        go. What writes them is given back, to flush it or to shut it down."""
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        # 1. The provider in use; when nobody set one up, one of ours.
        provider = self._provider or trace.get_tracer_provider()
        if not isinstance(provider, TracerProvider):
            provider = self._provider = TracerProvider()
        # 2. Written in the background: a turn never waits for the disk.
        processor = BatchSpanProcessor(exporter)
        provider.add_span_processor(processor)
        return processor

    # -------- TURN ---------------------------------------------------------------------
    async def turn(self, ctx: RunContext, call_next: NextTurn) -> AsyncGenerator[CoreEvent]:
        from ...core.messages import UserMessage

        # 1. The turn's span: what the user said is waiting in the inbox.
        task = "\n".join(UserMessage(source=ctx.user_id, content=said).shown() for said in ctx.inbox) or None
        span = self._tracer.start_span(
            f"invoke_agent {self.agent}",
            kind=SpanKind.INTERNAL,
            attributes=_clean({
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": self.agent,
                "user.id": ctx.user_id,
                "session.id": ctx.session_id,
                "max_ai.run_id": ctx.run_id,
                "max_ai.source_id": ctx.source_id,
                "langfuse.trace.metadata.run_id": ctx.run_id,
                "langfuse.trace.metadata.source_id": ctx.source_id,
                "max_ai.resumed": task is None,
                "langfuse.trace.name": self.agent,
                "langfuse.observation.type": "agent",
                "langfuse.trace.input": self._content(task),
                "langfuse.observation.input": self._content(task),
            }),
        )
        turn = self._turns[ctx.run_id] = _Turn(span)
        # 2. The turn: what happens in it, and how it ends.
        finish = None
        try:
            async for event in call_next():
                if isinstance(event, ReasoningCompleteEvent):
                    finish = event.finish_reason
                elif isinstance(event, ReasoningIterationEvent):
                    turn.step = event.iteration
                elif isinstance(event, SubagentEvent):
                    self._in_subagent(ctx, turn, event)
                else:
                    if isinstance(event, ConnectionErrorEvent):
                        turn.told.add((event.kind, event.name))
                    self._happened(event, span, self._scope(ctx, ctx.run_id))
                yield event
        except StopRun as error:
            # A middleware ended the turn: a warning with its message, not a failure.
            span.set_attributes(_clean({
                "langfuse.trace.output": self._content(error.message),
                "langfuse.observation.output": self._content(error.message),
                "max_ai.finish_reason": error.finish_reason,
                "langfuse.observation.level": "WARNING",
            }))
            raise
        except BaseException as error:
            span.set_attributes(_clean({"langfuse.trace.output": self._failed(span, error)}))
            raise
        else:
            # 3. The answer the user got.
            answer = self._answer(ctx)
            span.set_attributes(_clean({
                "langfuse.trace.output": self._content(answer),
                "langfuse.observation.output": self._content(answer),
                "max_ai.finish_reason": finish,
            }))
            if finish not in (None, "stop", "waiting_for_user"):
                span.set_attributes({"langfuse.observation.level": "WARNING"})
        finally:
            # 4. However it ended, what all its model calls used until then.
            self._turns.pop(ctx.run_id, None)
            self._tokens(span, turn.used)
            span.end()

    # -------- MODEL --------------------------------------------------------------------
    async def model(self, ctx: RunContext, call: ModelCall, call_next: NextModel) -> LLMResponse:
        span = self._model_span(ctx, call)
        try:
            result = await call_next(call)
        except BaseException as error:
            self._failed(span, error)
            span.end()
            raise
        self._answered(ctx, span, call.model_config, result.message, result.usage, result.model, result.finish_reason)
        return result

    async def stream(
        self, ctx: RunContext, call: ModelCall, call_next: NextStream
    ) -> AsyncGenerator[LLMChunk]:
        span, ended = self._model_span(ctx, call), False
        started, first = time.monotonic(), False
        said = ""  # the answer so far, for a call that is cut: no more of it than is shown
        try:
            async for chunk in call_next(call):
                # The first piece with something in it: how long the user waited to see the answer start.
                if not first and (chunk.content or chunk.thinking or chunk.writing or chunk.tool_call_chunk):
                    first = True
                    waited = int((time.monotonic() - started) * 1000)
                    span.set_attribute("max_ai.time_to_first_token_ms", waited)
                    span.set_attribute(
                        "langfuse.observation.completion_start_time", datetime.now(timezone.utc).isoformat(),
                    )
                if self.capture_content and chunk.content and len(said) <= self.max_content_chars:
                    said += chunk.content
                # The last chunk brings the whole message and what it used.
                if chunk.is_complete and chunk.message is not None:
                    self._answered(
                        ctx, span, call.model_config, chunk.message, chunk.usage or Usage(),
                        call.model, chunk.finish_reason,
                    )
                    ended = True
                yield chunk
        except BaseException as error:
            if not ended:
                self._failed(span, error, said)
                span.end()
            raise
        if not ended:  # the stream stopped without its last chunk
            span.set_attributes(_clean({
                "langfuse.observation.output": self._cut(said, "ended before it was complete"),
                "langfuse.observation.level": "WARNING",
            }))
            span.end()

    # -------- TOOLS --------------------------------------------------------------------
    async def tool(self, ctx: RunContext, record: ToolCallRecord, call_next: NextTool) -> ToolResult | None:
        # 1. What the person decided, when one did: how long it took and what they said.
        decided = record.approval_decided_at
        asked_person = decided is not None and not record.was_auto_approved
        rejected = record.status is ToolCallStatus.REJECTED
        judged = record.judged  # from an earlier turn, when a person was asked: already traced
        span = self._child(ctx, f"execute_tool {record.tool_name}", {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": record.tool_name,
            "gen_ai.tool.call.id": record.id,
            "gen_ai.tool.call.arguments": self._content(record.parameters),
            "max_ai.tool.status": record.status.value,
            "max_ai.approval.waited_ms": (
                int((decided - record.requested_at).total_seconds() * 1000) if asked_person and decided else None
            ),
            "max_ai.approval.reason": self._content(record.approval_reason) if asked_person else None,
            "langfuse.observation.type": "tool",
        })
        # 2. The call runs with its span as the current one: a subagent it starts
        #    has no turn here, so its spans hang under this call (see ``_child``).
        if (turn := self._turns.get(ctx.run_id)) is not None:
            turn.calls[record.id] = span
            self._inside.set((turn, record.id))
        try:
            with trace.use_span(span, record_exception=False, set_status_on_exception=False):
                result = await call_next(record)
        except BaseException as error:
            self._decided(ctx, span, record, judged)
            self._failed(span, error)
            span.end()
            raise
        # 3. Who let it run and why, known only now.
        self._decided(ctx, span, record, judged)
        # An agent called over A2A: the run whose own trace has all it did.
        if result is not None and (called := result.metadata.get("sub_agent_id")):
            span.set_attributes({
                "max_ai.sub_agent_id": called, "langfuse.observation.metadata.sub_agent_id": called,
            })
        # 4. None: it waits for a person; the next turn traces it again.
        if result is None:
            span.set_attributes({"gen_ai.tool.call.result": "waiting for the user"})
        elif result.success:
            span.set_attributes(_clean({"gen_ai.tool.call.result": self._content(result.result)}))
        elif rejected:
            # The person said no: not a failure of the tool.
            span.set_attributes(_clean({
                "gen_ai.tool.call.result": self._content(result.error),
                "langfuse.observation.level": "WARNING",
            }))
        elif result.failure_reason in self.CANCELLED:
            # A tool that hears the cancel answers with a result: shown as any other cancel.
            self._failed(span, asyncio.CancelledError())
        else:
            error = self._content(result.error)
            span.set_status(Status(StatusCode.ERROR, error or "tool failed"))
            span.set_attributes(_clean({
                "gen_ai.tool.call.result": error, "langfuse.observation.level": "ERROR",
            }))
        span.end()
        return result

    # -------- HELPERS ------------------------------------------------------------------
    @property
    def _tracer(self) -> trace.Tracer:
        return trace.get_tracer("max_ai", tracer_provider=self._provider)

    def _content(self, value: t.Any) -> str | None:
        if not self.capture_content or value is None:
            return None
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        return text if len(text) <= self.max_content_chars else text[: self.max_content_chars] + "…"

    def _child(self, ctx: RunContext, name: str, attributes: dict[str, t.Any]) -> Span:
        """A span under the turn's; on every span the user and the session, so
        per-observation filters find them, and the step of the loop it belongs to.
        A subagent's run has no turn: its spans go under the current span, its call."""
        turn, inside = self._turns.get(ctx.run_id), self._inside.get()
        # Its run is known from its first call: its events come without it.
        if turn is None and inside is not None:
            inside[0].runs[inside[1]] = ctx.run_id
        context = trace.set_span_in_context(turn.span) if turn is not None else None
        return self._tracer.start_span(
            name, context=context, kind=SpanKind.CLIENT,
            attributes=_clean({**attributes, **self._scope(ctx, ctx.run_id)}),
        )

    def _scope(self, ctx: RunContext, run: str | None) -> dict[str, t.Any]:
        """On every span under the turn's: whose it is, its run (a subagent has
        its own) and the step of the loop, also where Langfuse can filter by them."""
        turn = self._turns.get(run) if run is not None else None
        step = turn.step if turn is not None else None
        return {
            "user.id": ctx.user_id, "session.id": ctx.session_id,
            "max_ai.run_id": run, "langfuse.observation.metadata.run_id": run,
            "max_ai.step": step, "langfuse.observation.metadata.step": step,
        }

    def _in_subagent(self, ctx: RunContext, turn: _Turn, told: SubagentEvent) -> None:
        """What happened in a subagent, under its ``spawn_agent`` call and with its own run."""
        event, call = told.event, told.tool_call_id
        # What the turn's own agent already said is not connected is not repeated.
        if isinstance(event, ConnectionErrorEvent) and (event.kind, event.name) in turn.told:
            return
        self._happened(event, turn.calls.get(call, turn.span), self._scope(ctx, turn.runs.get(call)))

    def _happened(self, event: CoreEvent, parent: Span, scope: dict[str, t.Any]) -> None:
        """An event as a span under ``parent``; nothing for one that is not traced."""
        # 1. A compaction lasts: it has a span of its own kind.
        if isinstance(event, CompactionEvent):
            if event.changed:
                self._compacted(event, parent, scope)
            return
        if (marked := self._mark(event)) is None:
            return
        # 2. The rest happened at one moment: a span with no length, shown as an event.
        at = int(event.timestamp.timestamp() * 1_000_000_000)
        self._tracer.start_span(
            marked[0],
            context=trace.set_span_in_context(parent),
            start_time=at,
            attributes=_clean({**marked[1], **scope, "langfuse.observation.type": "event"}),
        ).end(end_time=at)

    def _mark(self, event: CoreEvent) -> tuple[str, dict[str, t.Any]] | None:
        """What happened at one moment of the turn, with its name; None for
        the rest. Its text is content: left out when content is."""
        if isinstance(event, ModelRetryEvent):
            return "model_retry", {
                "max_ai.retry.attempt": event.attempt, "max_ai.retry.max_attempts": event.max_attempts,
                "max_ai.retry.delay_seconds": event.delay, "max_ai.retry.reason": event.reason,
                "langfuse.observation.level": "WARNING",
            }
        if isinstance(event, LoopNoticeEvent):
            return "loop_notice", {
                "max_ai.notice.kind": event.kind,
                "langfuse.observation.output": self._content(event.message or None),
            }
        if isinstance(event, ToolApprovalEvent):
            return "tool_approval", {
                "gen_ai.tool.name": event.tool_name, "gen_ai.tool.call.id": event.tool_call_id,
                "max_ai.approval.reason": self._content(event.reason_for_approval),
            }
        if isinstance(event, UserInputRequestEvent):
            return "user_input_request", {
                "gen_ai.tool.name": event.tool_name, "gen_ai.tool.call.id": event.tool_call_id,
            }
        if isinstance(event, ConnectionErrorEvent):
            return "connection_error", {
                "max_ai.connection.kind": event.kind, "max_ai.connection.name": event.name,
                "max_ai.connection.problem": event.problem.value,
                "langfuse.observation.output": self._content(event.text),
                "langfuse.observation.level": "WARNING",
            }
        return None

    def _model_span(self, ctx: RunContext, call: ModelCall) -> Span:
        messages = [{"role": m.role, "content": m.shown()} for m in call.messages]
        return self._child(ctx, f"chat {call.model}", {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": call.model,
            "gen_ai.request.tools": len(call.tools) or None,
            "max_ai.request.tool_names": [tool.name for tool in call.tools] or None,
            "max_ai.request.output_format": call.output_format.__name__ if call.output_format else None,
            "langfuse.observation.type": "generation",
            "langfuse.observation.input": self._content(messages),
        })

    def _answered(
        self,
        ctx: RunContext,
        span: Span,
        config: ModelConfig | None,
        message: AssistantMessage,
        usage: Usage,
        model: str,
        finish_reason: str | None,
    ) -> None:
        """What the model said and what it used, on its span; then it ends."""
        output: t.Any = message.text()
        if message.tool_calls:
            calls = [{"name": c.tool_name, "arguments": c.parameters} for c in message.tool_calls]
            output = {"content": output, "tool_calls": calls} if output else {"tool_calls": calls}
        self._spent(ctx, span, usage)
        span.set_attributes(_clean({
            "gen_ai.response.model": model,
            "gen_ai.response.finish_reasons": [finish_reason] if finish_reason else None,
            # Already counted in the input tokens: the part the provider read from its cache.
            "gen_ai.usage.cache_read.input_tokens": usage.tokens_cached or None,
            "langfuse.observation.output": self._content(output),
            "langfuse.observation.cost_details": _cost(config, usage.tokens_input, usage.tokens_output),
        }))
        span.end()

    def _spent(self, ctx: RunContext, span: Span, usage: Usage) -> None:
        """The tokens of one model call, on its span and in the total of its
        turn: a subagent's run has none, its turn is the one of its call."""
        inside = self._inside.get()
        turn = self._turns.get(ctx.run_id) or (inside[0] if inside is not None else None)
        if turn is not None:
            turn.used += usage
        self._tokens(span, usage)

    @staticmethod
    def _tokens(span: Span, usage: Usage) -> None:
        span.set_attributes({
            "gen_ai.usage.input_tokens": usage.tokens_input, "gen_ai.usage.output_tokens": usage.tokens_output,
        })

    def _compacted(self, event: CompactionEvent, parent: Span, scope: dict[str, t.Any]) -> None:
        """A compaction that ended, as a span of its own: what it took out. What
        it used is on the ``chat`` that wrote the summary."""
        # 1. It is told when it is over: its start is the end less what it took.
        ended = int(event.timestamp.timestamp() * 1_000_000_000)
        span = self._tracer.start_span(
            f"compaction {event.strategy}",
            context=trace.set_span_in_context(parent),
            kind=SpanKind.INTERNAL,
            start_time=ended - event.duration_ms * 1_000_000,
            attributes=_clean({
                **scope,
                "max_ai.compaction.strategy": event.strategy,
                "max_ai.compaction.tokens_before": event.tokens_before,
                "max_ai.compaction.tokens_after": event.tokens_after,
                "max_ai.compaction.removed": event.removed,
                "max_ai.compaction.kept": event.kept_message_count,
                "langfuse.observation.output": self._content(event.summary),
            }),
        )
        # 2. Messages that left with no summary: the model lost them.
        if event.summary_failed:
            span.set_status(Status(StatusCode.ERROR, "the summary could not be written"))
        span.end(end_time=ended)

    def _decided(self, ctx: RunContext, span: Span, record: ToolCallRecord, before: JudgeCall | None) -> None:
        """Who let a call run and why, on its span; the judge as a step under it.
        ``before``: what the judge had said when the call came in, already traced."""
        if record.judged is not None and record.judged is not before:
            self._judge(ctx, span, record.judged)
        by = record.approved_by.value if record.approved_by else None
        span.set_attributes(_clean({
            "max_ai.approval.by": by, "langfuse.observation.metadata.approved_by": by,
            "max_ai.approval.reason": self._content(record.approval_reason or None),
        }))

    def _judge(self, ctx: RunContext, call: Span, judged: JudgeCall) -> None:
        """The judge under the call it read: told when it is over, with its own times."""
        span = self._tracer.start_span(
            f"judge {judged.model}",
            context=trace.set_span_in_context(call),
            kind=SpanKind.CLIENT,
            start_time=int(judged.started_at.timestamp() * 1_000_000_000),
            attributes=_clean({
                **self._scope(ctx, ctx.run_id),
                "gen_ai.request.model": judged.model,
                "max_ai.judge.safe": judged.safe,
                "langfuse.observation.type": "guardrail",
                "langfuse.observation.input": self._content(judged.read),
                "langfuse.observation.output": self._content(judged.said),
                "langfuse.observation.level": "WARNING" if judged.safe is None else None,
            }),
        )
        # The tokens it used, when it said them.
        if judged.usage is not None:
            self._spent(ctx, span, judged.usage)
        span.end(end_time=int(judged.ended_at.timestamp() * 1_000_000_000))

    def _cut(self, said: str, end: str) -> str | None:
        """What was said and how it ended: a long text is shortened, never its end."""
        shown, how = self._content(said), self._content(f"[{end}]")
        return f"{shown}\n{how}" if shown else how

    def _failed(self, span: Span, error: BaseException, said: str = "") -> str | None:
        """What cut the span, on it, after what it had ``said``; whoever calls
        ends the span. Gives back what it left as the output."""
        # Stopped from outside (esc, the host): not a failure of the agent.
        if isinstance(error, (asyncio.CancelledError, GeneratorExit)):
            end = "cancelled"
            span.set_attributes({"max_ai.cancelled": True, "langfuse.observation.level": "WARNING"})
        else:
            end = f"{type(error).__name__}: {error}"
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, end))
        output = self._cut(said, end)
        span.set_attributes(_clean({"langfuse.observation.output": output}))
        return output

    @staticmethod
    def _answer(ctx: RunContext) -> t.Any:
        """The last thing the agent said, in its structured form when it has one."""
        from ...core.messages import AssistantMessage

        last = next((m for m in reversed(ctx.messages) if isinstance(m, AssistantMessage)), None)
        if last is None:
            return None
        return last.structured_output.model_dump() if last.structured_output else last.text()


def _clean(attributes: dict[str, t.Any]) -> dict[str, t.Any]:
    """OpenTelemetry attributes can't be None."""
    return {key: value for key, value in attributes.items() if value is not None}


def _cost(config: ModelConfig | None, tokens_in: int | None, tokens_out: int | None) -> str | None:
    if config is None or config.input_cost_per_mtok is None or config.output_cost_per_mtok is None:
        return None
    cost_in = (tokens_in or 0) * config.input_cost_per_mtok / 1_000_000
    cost_out = (tokens_out or 0) * config.output_cost_per_mtok / 1_000_000
    return json.dumps({"input": cost_in, "output": cost_out, "total": cost_in + cost_out})


def configure_langfuse(
    *,
    public_key_env: str = "LANGFUSE_PUBLIC_KEY",
    secret_key_env: str = "LANGFUSE_SECRET_KEY",
    host_env: str = "LANGFUSE_HOST",
    set_global: bool = True,
) -> TracerProvider:
    """Send spans to Langfuse over OTLP/HTTP; keys come from env vars.

    Returns the provider: call ``provider.force_flush()`` before a serverless
    function returns (it may be frozen with spans still buffered) and
    ``provider.shutdown()`` when the process exits.
    """
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    public, secret = os.getenv(public_key_env), os.getenv(secret_key_env)
    if not public or not secret:
        raise ValueError(f"Set {public_key_env} and {secret_key_env} to send traces to Langfuse")
    host = (os.getenv(host_env) or "https://cloud.langfuse.com").rstrip("/")
    token = base64.b64encode(f"{public}:{secret}".encode()).decode()
    exporter = OTLPSpanExporter(
        endpoint=f"{host}/api/public/otel/v1/traces",
        headers={"Authorization": f"Basic {token}", "x-langfuse-ingestion-version": "4"},
    )
    provider = TracerProvider(resource=Resource.create({"service.name": "max_ai"}))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    if set_global:
        trace.set_tracer_provider(provider)
    return provider


__all__ = ["TracingConfig", "TracingMiddleware", "configure_langfuse"]
