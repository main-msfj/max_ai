"""ToolDispatcher: where the registry and the sandbox meet. It receives a
tool call, checks it, waits for approval, runs it and closes its record."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable, Iterable, Sequence

from ...base.tools import CoreTool, Spawn, ToolContext
from ...loggers import ScopedLogger
from ...types.tool_call import ToolCallRecord, ToolResult
from ..cancellation import CancellationToken
from ..event_type import (
    CoreEvent,
    ToolApprovalEvent,
    ToolAutoApprovalEvent,
    ToolCallEvent,
    ToolCallResponseEvent,
    UserInputRequestEvent,
)
from ..messages import TextPart, ToolCall, ToolMessage
from .hook import ToolHook
from .registry import ToolRegistry

if TYPE_CHECKING:
    from ...background import HostTasks
    from ...base.sandbox import SandboxCore
    from ...types.run_context import RunContext
    from ..middleware.chain import MiddlewareChain

logger = logging.getLogger(__name__)
log = ScopedLogger(logger, scope=["ToolDispatcher"])

Emit = Callable[[Any], None]

# What the model reads. General on purpose: who denied and why is the hook's to say.
DENIED = "The tool call was denied."
NO_ONE = (
    "This call needs a person's approval and a subagent has nobody to ask. Nothing ran. "
    "Do the task in a way that does not need it, or say in your answer what you could not do."
)
USER_SAID_NO = (
    "The user said no to this call, so nothing ran. Do not repeat it. Go on "
    "without it, or ask the user what they want instead."
)
INTERRUPTED = (
    "The tool call was interrupted and may not have finished. Check before calling it again."
)
CANNOT_RUN = "The tool call could not be run. Call the tool again if you still need it."
NOT_ANSWERED = "The user did not answer."
CANCELLED = "The user cancelled the call."
STILL_WORKING = (
    "{tool} is still working and goes on in the background. Do not call it again for this. "
    "Its result arrives by itself, in a message, when it is ready. Go on with what does not "
    "need it, or tell the user it is still working."
)


class ToolDispatcher:
    """Runs the calls of one user: build it with the tools and that user's
    sandbox (``sandbox.bind(identifier)``); without a sandbox it runs the
    tools that work on the host.

    ``hook`` is asked at the four moments of a call: before, permission,
    after and failed. ``middleware`` sees every call and what it answers. A call
    that waits for a person returns None: the application answers with
    ``record.approve()`` / ``record.reject()`` and dispatches it again.
    """

    READS = "\0reads"  # the batch of read-only calls: never a tool's name
    NOT_READ = (
        "the arguments of this call to {tool} are not a valid JSON object, so nothing ran. Either "
        "the JSON was written wrong, or your answer reached its length limit and the call "
        "was cut. Call {tool} again with valid JSON. If the arguments were long, send less "
        "in each call and do the work in several smaller calls."
    )
    NOT_OPENED = (
        "The sandbox could not be opened, so {tool} did not run. Try once more; "
        "if it fails again, tell the user the sandbox is not available now."
    )

    def __init__(
        self,
        registry: ToolRegistry,
        sandbox: SandboxCore | None = None,
        *,
        hook: ToolHook | None = None,
        middleware: MiddlewareChain | None = None,
        deps: dict[str, Any] | None = None,
        skills: Sequence[str] = (),
        timeout: float = 360,
        max_parallel: int = 8,
        open_sandbox: Callable[[], Awaitable[SandboxCore]] | None = None,
        cancellation: CancellationToken | None = None,
        spawn: Spawn | None = None,
        alone: bool = False,
        host: HostTasks | None = None,
    ) -> None:
        self.registry = registry
        self.sandbox = sandbox
        self.open_sandbox = open_sandbox  # gives the sandbox when a tool first needs it and there is none yet
        self.cancellation = cancellation  # the turn's, handed to every tool
        self.spawn = spawn  # handed to every tool: starts a subagent of the agent
        self.alone = alone  # nobody can be asked: a subagent's turn
        self.host = host  # holds the calls that go on in the background; None: all are waited for
        self.hook = hook or ToolHook()
        self.middleware = middleware
        self.source = "tool_dispatcher"  # who the events say they come from
        self.deps = deps or {}  # the developer's own objects, handed to every tool
        self.skills = tuple(skills)  # the skills loaded for this agent, handed to every tool
        self.timeout = timeout  # seconds one call may run
        self.max_parallel = max_parallel  # read-only calls that may run at once
        self._active: set[str] = set()
        # Calls running now: id -> the tool and its to_background.
        self._running: dict[str, tuple[CoreTool, asyncio.Event]] = {}

    def send_to_background(self, *, commands: bool = True) -> None:
        """Stop waiting for the calls running now that can go on by themselves:
        bash's commands and the tools with ``background_after``. ``commands``
        False leaves bash's: the user wrote, and did not ask to send them."""
        for tool, told in self._running.values():
            if commands or tool.background_after is not None:
                told.set()

    # -------- MANY CALLS ---------------------------------------------------------
    async def dispatch_many(
        self,
        records: Iterable[ToolCallRecord],
        ctx: RunContext,
    ) -> AsyncIterator[CoreEvent | ToolMessage]:
        """Stream tool events and transcript results, preserving call order.
        Calls next to each other that may (see ``_batches``) run at once."""
        # None marks the end of the stream.
        queue: asyncio.Queue[CoreEvent | ToolMessage | None] = asyncio.Queue()

        async def run(record: ToolCallRecord, limit: asyncio.Semaphore) -> ToolResult | None:
            async with limit:
                return await self.dispatch(record, ctx, queue.put_nowait)

        async def produce() -> None:
            try:
                for batch in self._batches(list(records)):
                    # One that waits its place has not started: its time is not counted yet.
                    limit = asyncio.Semaphore(self._at_once(batch))
                    results = await asyncio.gather(*(run(record, limit) for record in batch))
                    # Results enter the transcript in call order, whatever finished first.
                    for record, result in zip(batch, results):
                        if result is not None:
                            queue.put_nowait(self.tool_message(record, result))
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(produce())
        try:
            while (item := await queue.get()) is not None:
                yield item
            await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _batches(self, records: list[ToolCallRecord]) -> list[list[ToolCallRecord]]:
        """Calls next to each other run at once when all are read-only, or all are
        of one tool that allows it (``parallel``); any other call runs alone, so
        "write A, read A" keeps its order."""
        batches: list[list[ToolCallRecord]] = []
        previous: str | None = None  # what the last batch takes more of
        for record in records:
            self._unwrap(record)
            tool = self.registry.get(record.tool_name)
            kind = None
            if tool is not None and tool.read_only:
                kind = self.READS
            elif tool is not None and tool.parallel:
                kind = tool.name
            if kind is not None and kind == previous:
                batches[-1].append(record)
            else:
                batches.append([record])
            previous = kind
        return batches

    def _at_once(self, batch: list[ToolCallRecord]) -> int:
        """How many calls of ``batch`` run at the same time."""
        tool = self.registry.get(batch[0].tool_name)
        own = tool.parallel if tool is not None else 0
        return min(self.max_parallel, own) if own else self.max_parallel

    # -------- THE CONVERSATION ---------------------------------------------------
    @staticmethod
    def tool_message(record: ToolCallRecord, result: ToolResult) -> ToolMessage:
        """The message that answers ``record``'s call in the conversation."""
        text = (
            json.dumps(result.result, ensure_ascii=False, default=str)
            if result.success
            else result.error or "Tool failed"
        )
        return ToolMessage(
            source=record.tool_name,
            tool_call_id=record.id,
            tool_name=record.called_as or record.tool_name,
            success=result.success,
            error=result.error or None,
            content=[TextPart(text=text), *result.images] if result.images else text,
        )

    @classmethod
    def close_unanswered(cls, ctx: RunContext) -> None:
        """Close every open question. Call it before a new user message:
        each tool call needs its answer first, or the provider rejects it."""
        for record in ctx.tool_state.pending_user_input:
            result = ToolResult.tool_failure(record.id, NOT_ANSWERED)
            record.force_consume(result)
            ctx.messages.append(cls.tool_message(record, result))

    @classmethod
    def answer_unanswered(cls, ctx: RunContext, records: Iterable[ToolCallRecord]) -> None:
        """Give each of ``records`` the ToolMessage it lacks. A call that never
        started is closed as cancelled, so it does not run on the next turn."""
        answered = {m.tool_call_id for m in ctx.messages if isinstance(m, ToolMessage)}
        for record in records:
            if record.id in answered:
                continue
            if not record.is_consumed and not record.is_executing:
                record.force_consume(record.result or ToolResult.cancelled_before_start(record.id))
            if record.result is not None:
                ctx.messages.append(cls.tool_message(record, record.result))

    @classmethod
    def close_interrupted(cls, ctx: RunContext, reason: str | None = None) -> None:
        """The turn was stopped: every open call gets its answer, so the
        conversation can go on. ``reason``: the system stopped it, not the user."""
        state = ctx.tool_state
        open_calls = [r for r in state.records.values() if not r.is_consumed]
        # 1. Stopped by the system: each call that did not run says why.
        if reason is not None:
            for record in open_calls:
                if not record.is_executing:
                    record.force_consume(ToolResult.tool_failure(record.id, reason))
        # 2. Questions nobody answered, calls left running, and the missing answers.
        cls.close_unanswered(ctx)
        for record in open_calls:
            if record.is_executing:
                state.fail_stale(record.id, reason or CANCELLED)
        cls.answer_unanswered(ctx, open_calls)

    # -------- ONE CALL -----------------------------------------------------------
    async def dispatch(
        self,
        record: ToolCallRecord,
        ctx: RunContext,
        emit: Emit | None = None,
    ) -> ToolResult | None:
        """Run one call. None means it waits for a person: approve or answer
        it and dispatch it again."""
        emit = emit or _silent
        if record.is_consumed:
            return record.result
        self._unwrap(record)
        # This same call is running right now: that run will answer it.
        if record.id in self._active:
            log.child(tool_call_id=record.id).warning("Tool call dispatched while it runs")
            return None
        # Left running by a run that died: nobody will finish it, so close it.
        if record.is_executing:
            record.mark_stale_as_failed(INTERRUPTED)
            log.child(tool_call_id=record.id).warning("Tool call left running was closed")
            assert record.result is not None
            emit(
                ToolCallResponseEvent(
                    source=self.source, tool_call_id=record.id, tool_result=record.result
                )
            )
            return record.result
        self._active.add(record.id)
        try:
            # Every call passes through the middlewares, whatever happens to it.
            if self.middleware:
                result = await self.middleware.tool(
                    ctx, record, lambda given: self._dispatch(given, ctx, emit)
                )
            else:
                result = await self._dispatch(record, ctx, emit)
            # The record closes with what the middlewares left: that is kept and shown.
            return None if result is None else self._finish(record, result, emit)
        finally:
            self._active.discard(record.id)

    async def _dispatch(
        self,
        record: ToolCallRecord,
        ctx: RunContext,
        emit: Emit,
    ) -> ToolResult | None:
        emit(
            ToolCallEvent(
                source=self.source,
                tool_name=record.tool_name,
                parameters=record.parameters,
                tool_call_id=record.id,
            )
        )
        if record.is_rejected:
            said = f" They said: {record.approval_reason}" if record.approval_reason else ""
            return ToolResult.approval_denied(record.id, USER_SAID_NO + said)

        # Can this call run at all?
        tool = self._check(record)
        if isinstance(tool, ToolResult):
            return tool
        tool_ctx = ToolContext(
            ctx, self.sandbox, emit, dict(self.deps), self.cancellation, self.skills,
            self.hook.max_result_chars, self.spawn,
        )

        # 1. before: the hook may stop the call here.
        if (answered := await self.hook.before(tool, record, tool_ctx)) is not None:
            return answered

        # 2. permission: run it, deny it, or wait for the user.
        ready = await self._permission(tool, record, tool_ctx, emit)
        if isinstance(ready, ToolResult):
            return ready
        if not ready:
            return None

        # 3. A tool that works in the sandbox opens it the first time; one that
        #    cannot be opened is an error the model reads, with the reason in the log.
        if tool.sandbox and self.sandbox is None and self.open_sandbox is not None:
            try:
                self.sandbox = await self.open_sandbox()
            except Exception:  # noqa: BLE001 — never ends the turn
                logger.warning("The sandbox could not be opened for %s", tool.name, exc_info=True)
                return ToolResult.execution_error(record.id, self.NOT_OPENED.format(tool=tool.name))
        tool_ctx.sandbox = self.sandbox

        # 4 and 5. Run it; the hook sees how it went.
        return await self._execute(tool, record, tool_ctx, emit)

    def _unwrap(self, record: ToolCallRecord) -> None:
        """A call through a door (``call_tool``) becomes the call to the real
        tool, once: checks, permission and hooks only see the real tool."""
        if record.called_as is not None or record.is_consumed:
            return
        tool = self.registry.get(record.tool_name)
        target = tool.unwrap(record.parameters) if tool is not None else None
        if target is not None:
            record.called_as = record.tool_name
            record.tool_name, record.parameters = target

    def _check(self, record: ToolCallRecord) -> CoreTool | ToolResult:
        """The tool this call names, or why the call cannot run."""
        tool = self.registry.get(record.tool_name)
        if tool is None:
            return ToolResult.execution_error(record.id, "Unknown tool")
        # Arguments that were not JSON: said plainly, before any other check.
        if ToolCall.is_unreadable(record.parameters):
            return ToolResult.invalid_parameters(record.id, self.NOT_READ.format(tool=tool.name))
        try:
            validation = tool.validate_parameters(record)
        except (ValueError, TypeError) as error:
            return ToolResult.invalid_parameters(record.id, str(error))
        if not validation.is_tool_valid:
            return ToolResult.invalid_parameters(
                record.id, validation.msg_error or "Invalid arguments"
            )
        if tool.sandbox and self.sandbox is None and self.open_sandbox is None:
            return ToolResult.execution_error(record.id, f"{tool.name} needs a sandbox")
        return tool

    async def _permission(
        self, tool: CoreTool, record: ToolCallRecord, tool_ctx: ToolContext, emit: Emit
    ) -> bool | ToolResult:
        """True: run it now. False: it waits for a person. A result: denied."""
        # A person will see this call anyway: no approval on top of it.
        # Alone, nobody waits: the call runs like any other.
        if not self.alone and tool.waits(record, tool_ctx.run_context) and record.result is None:
            if not record.is_awaiting_input:
                record.await_user_input()
            emit(
                UserInputRequestEvent(
                    source=self.source,
                    tool_call_id=record.id,
                    tool_name=record.tool_name,
                    parameters=record.parameters,
                )
            )
            return False
        # Asked once per call: after the user approves, the record no longer waits.
        if record.is_pending_approval:
            answer = await self.hook.permission(tool, record, tool_ctx)
            # It would ask and there is nobody: denied, and the turn goes on.
            if answer is None and self.alone:
                record.approval_reason = NO_ONE
                answer = False
            if answer is None:
                emit(
                    ToolApprovalEvent(
                        source=self.source,
                        tool_name=record.tool_name,
                        parameters=record.parameters,
                        tool_call_id=record.id,
                        reason_for_approval=(
                            record.parameters.get("description")
                            or f"Approval required for '{record.tool_name}'"
                        ),
                    )
                )
                return False
            if answer is False:
                return ToolResult.approval_denied(record.id, record.approval_reason or DENIED)
            record.auto_approve()
            emit(
                ToolAutoApprovalEvent(
                    source=self.source, tool_call_id=record.id, tool_name=record.tool_name
                )
            )
        if not record.is_actionable:
            return ToolResult.execution_error(record.id, CANNOT_RUN)
        return True

    async def _execute(
        self,
        tool: CoreTool,
        record: ToolCallRecord,
        tool_ctx: ToolContext,
        emit: Emit,
    ) -> ToolResult:
        """Run the tool. Only calls that passed ``before`` and ``permission``
        get here. One that goes on in the background answers that it still works."""
        record.start_execution()
        self._running[record.id] = (tool, tool_ctx.to_background)
        task = asyncio.create_task(self._run(tool, record, tool_ctx))
        try:
            # 1. It still works and may go on by itself: handed over, and the turn goes on.
            if self.host is not None and await self._still_works(tool, tool_ctx, task):
                label = tool.label(record)
                if self.host.keep(tool_ctx.run_context, record.id, tool, label, task):
                    tool_ctx.emit_event = None  # nobody listens to this turn's events later
                    if self.middleware:
                        self.middleware.background(tool_ctx.run_context, record, task)
                    text = STILL_WORKING.format(tool=label)
                    return ToolResult.success_result(record.id, text, {"background": True})
            # 2. Any other is waited for to its end.
            await asyncio.wait({task})
            return task.result()
        except asyncio.CancelledError:
            # The turn was stopped: the tool too. Not a hook's business: the record
            # is closed and the cancel goes on.
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self._finish(record, ToolResult.cancelled_during_execution(record.id), emit)
            raise
        finally:
            self._running.pop(record.id, None)

    @staticmethod
    async def _still_works(tool: CoreTool, tool_ctx: ToolContext, task: asyncio.Task[ToolResult]) -> bool:
        """Wait for the first of three: the call ends, someone says to stop
        waiting, or its time passes. True: it may go on by itself and still works."""
        if tool.background_after is None:
            return False
        told = asyncio.ensure_future(tool_ctx.to_background.wait())
        try:
            await asyncio.wait(
                {task, told}, timeout=tool.background_after, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            told.cancel()
        return not task.done()

    async def _run(self, tool: CoreTool, record: ToolCallRecord, tool_ctx: ToolContext) -> ToolResult:
        """The tool and what the hook does with its result, waited for or not."""
        async def invoke() -> object:
            # object: a user's tool may return anything; checked below.
            if record.result is not None:  # a person already produced it
                return record.result
            return await tool.execute(record, tool_ctx)

        # 1. A tool stops itself at its own limit (bash inside the sandbox);
        #    this is only the net for one that never returns.
        limit = self.timeout
        try:
            limit = getattr(tool, "timeout", None) or self.timeout
            result = await asyncio.wait_for(invoke(), timeout=limit + 30)
            if not isinstance(result, ToolResult) or result.tool_call_id != record.id:
                result = ToolResult.execution_error(record.id, "Invalid tool result")
        except asyncio.TimeoutError:
            result = ToolResult.timeout(record.id, limit)
        except Exception as error:
            result = ToolResult.execution_error(record.id, str(error))
        # 2. The hook sees how it went.
        react = self.hook.after if result.success else self.hook.failed
        return await react(tool, record, tool_ctx, result)

    def _finish(self, record: ToolCallRecord, result: ToolResult, emit: Emit) -> ToolResult:
        """Close the record with ``result`` and tell the outside."""
        # The result is built after the tool ran: stamp the real start and end.
        now = datetime.now(timezone.utc)
        result = result.model_copy(
            update={"started_at": record.started_at or now, "completed_at": now}
        )
        if record.is_executing:
            record.mark_consumed(result)
        else:
            record.force_consume(result)
        emit(ToolCallResponseEvent(source=self.source, tool_call_id=record.id, tool_result=result))
        return result


def _silent(event: Any) -> None:
    """Nobody listens: used when a call is dispatched without ``emit``."""
