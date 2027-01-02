"""The agent for a host: it runs the turns, saves the conversations, watches
the background tasks and keeps the spans of each turn.

A host in the same process (the CLI) calls its methods; ``http.py`` gives
the same over HTTP. One agent, one user.
"""

from __future__ import annotations

import asyncio
import logging
import re
import typing as t
from collections.abc import AsyncIterator
from contextlib import suppress

from ...agents.agent import Agent
from ...background import BackgroundTask, BackgroundType, BackgroundWatcher
from ...base.loop import LoopState
from ...base.memory import CoreMemory, Fact
from ...base.sandbox import TaskStatus
from ...base.session_store import CoreSessionStore, validate_id
from ...capabilities.loop import ReactLoop
from ...capabilities.middleware import TracingMiddleware
from ...capabilities.session_store.sqlite import SQLiteSessionStore
from ...capabilities.tools.ask_user import AskUserTool
from ...capabilities.tools.todos import WriteTodosTool
from ...config import setting
from ...core.cancellation import CancellationToken
from ...core.messages import HARNESS_SOURCE, Message
from ...core.model.session import SessionInfo
from ...types.run_context import RunContext
from .http import Routes
from .talk import Begun, Sent, Talk, Told

if t.TYPE_CHECKING:
    from opentelemetry.sdk.trace import SpanProcessor

    from ...capabilities.middleware.span_store import SQLiteSpanExporter

logger = logging.getLogger(__name__)


class AgentServer:
    """The agent for a host: it runs the turns, saves the conversations,
    watches the background tasks and keeps the spans. A host in this process
    calls its methods; app gives the same over HTTP."""

    FULL: t.ClassVar[str] = "This conversation reached its maximum length. Start a new session to continue."

    def __init__(
        self, agent: Agent, store: CoreSessionStore | None = None, user_id: str = "user",
        memory: CoreMemory | None = None, *, deps: t.Mapping[str, t.Any] | None = None,
        secrets: t.Mapping[str, str | None] | None = None,
    ) -> None:
        self.agent = agent
        self.deps = deps  # given to the agent in every turn, as they are
        self.secrets = secrets  # None: the host gives them to the agent itself
        # No store given: always SQLite, so the conversations and their spans are kept.
        self.store = store or self.own_store(agent.name)
        self.user_id = validate_id("user_id", user_id)
        self.memory = memory if memory is not None else agent.memory  # the user's facts, read without the model
        self.talks: dict[str, Talk] = {}
        self.kept: SQLiteSpanExporter | None = None  # where the spans are read from
        self.writer: SpanProcessor | None = None  # what writes them
        self.app = Routes(self).app  # the same methods, over HTTP

    # -------- START AND END -----------------------------------------------------------
    def start(self) -> None:
        """Keep the spans of every turn in the file of the conversations:
        for an agent with ``TracingMiddleware`` and a SQLite store."""
        tracing = next((m for m in self.agent.middlewares if isinstance(m, TracingMiddleware)), None)
        if tracing is None or not isinstance(self.store, SQLiteSessionStore):
            return
        try:
            from ...capabilities.middleware.span_store import SQLiteSpanExporter
        except ImportError:
            return  # opentelemetry-sdk is not installed: no spans are kept
        try:
            self.kept = SQLiteSpanExporter(self.store.path)
        except Exception:  # noqa: BLE001 — the spans are not kept, the server starts
            logger.warning("The spans cannot be kept", exc_info=True)
            return
        self.writer = tracing.export_to(self.kept)

    async def close(self) -> None:
        # 1. No turn is left running; what it did is saved by the turn itself,
        #    and none of them starts a watch on its way out.
        for talk in self.talks.values():
            talk.left = True
            for running in (talk.watch, talk.job):
                if running is not None:
                    running.cancel()
                    with suppress(asyncio.CancelledError):
                        await running
        # 2. The agent first: the calls it cuts end their spans. Then all are written.
        try:
            await self.agent.close()
        finally:
            if self.writer is not None:
                self.writer.shutdown()

    # -------- WHAT A HOST CALLS ---------------------------------------------------------
    async def open(self, session_id: str) -> Talk:
        """The conversation with that id: the one open, the one saved, or a
        new one. Its ``ctx`` is the history."""
        validate_id("session_id", session_id)
        if session_id not in self.talks:
            ctx = await self.store.load(self.user_id, session_id)
            # The keys, once, before anything of the conversation is looked at.
            if self.secrets is not None:
                await self.agent.use_secrets(self.secrets)
            # Two requests may load at once: the first to finish is the one kept.
            self.talks.setdefault(session_id, Talk(ctx or RunContext(user_id=self.user_id, session_id=session_id)))
        talk = self.talks[session_id]
        talk.left = False
        # Opened while background tasks run: watched from now, not from the next turn.
        if BackgroundWatcher.expected(talk.ctx) and talk.watch is None and not talk.busy:
            talk.watch = asyncio.create_task(self._watch(talk))
        return talk

    async def sessions(self) -> list[SessionInfo]:
        """The saved conversations of the user, the newest first."""
        return await self.store.list_sessions(self.user_id)

    async def delete(self, talk: Talk) -> bool:
        """Stop the conversation and forget it; whether it was saved."""
        await self.stop(talk)
        if talk.watch is not None:
            talk.watch.cancel()
        self.talks.pop(str(talk.ctx.session_id), None)
        return await self.store.delete(self.user_id, str(talk.ctx.session_id))

    def send(self, talk: Talk, text: str) -> None:
        """What the user says. A turn that runs reads it at its next step, and
        stops waiting for an MCP call or its subagents to get there."""
        if not text.strip():
            raise ValueError("text is needed")
        if talk.busy:
            talk.ctx.inbox.append(text)
            self.agent.send_to_background(talk.ctx, commands=False)
        # At its maximum length: refused when a message arrives, never in the middle of a turn.
        elif talk.ctx.compaction.compactions >= setting.harness_session_compactions:
            raise ValueError(self.FULL)
        else:
            self._start(talk, text)

    async def history(self, talk: Talk) -> list[Message]:
        """The whole conversation as it is saved, for the host to show: what
        a compaction took out of the model's window too."""
        return await self.store.history(self.user_id, str(talk.ctx.session_id))

    async def listen(self, talk: Talk) -> AsyncIterator[Told]:
        """What happens in the conversation from now on, as it happens."""
        queue: asyncio.Queue[Told] = asyncio.Queue()
        talk.listeners.append(queue)
        try:
            # Calls that already wait are told first: who arrives late can still answer.
            if not talk.busy and (waiting := self.waiting(talk.ctx)):
                yield {"event_type": "waiting", "calls": waiting}
            while True:
                yield await queue.get()
        finally:
            talk.listeners.remove(queue)

    async def approve(self, talk: Talk, call_id: str, approve: bool, *, always: bool = False) -> bool:
        """Approve or deny one call that waits; the turn goes on when none
        is left. ``always`` keeps a rule in what the user chose (never over
        HTTP). Whether a rule was kept."""
        record = talk.ctx.tool_state.records.get(call_id)
        if talk.busy or record is None or not record.is_pending_approval:
            raise ValueError("no such call waits for approval")
        kept = False
        if approve:
            kept = await self.agent.approve(talk.ctx, record.id, always=always)
        else:
            record.reject()
        self._go_on(talk)
        return kept

    def answer(
        self, talk: Talk, call_id: str, answers: dict[str, str | list[str]] | None = None,
        *, accept: bool = False, comment: str | None = None,
    ) -> None:
        """Answer one call that asks: ``answers`` by question, or ``accept``
        and ``comment`` for a plan. The turn goes on when none is left."""
        record = talk.ctx.tool_state.records.get(call_id)
        if talk.busy or record is None or not record.is_awaiting_input:
            raise ValueError("no such call waits for an answer")
        if record.tool_name == WriteTodosTool.TOOL_NAME:
            record.store_result(WriteTodosTool.answer(record, talk.ctx, accept, comment))
        else:
            record.store_result(AskUserTool.answer(record, answers or {}))
        self._go_on(talk)

    async def stop(self, talk: Talk) -> None:
        """Stop the turn that runs, or give up the calls that wait for the user.
        What was done stays in the conversation."""
        # 1. A turn runs: it is stopped and closes its own calls. One that is
        #    already being saved ends by itself.
        if talk.job is not None and talk.busy:
            talk.cancellation.cancel()
            with suppress(asyncio.CancelledError):
                await talk.job
            return
        # 2. None runs but calls wait: closed as those of a stopped turn, and saved.
        if self.waiting(talk.ctx):
            self.agent.interrupt(talk.ctx)
            await self.store.save(talk.ctx)
            talk.tell({"event_type": "stopped"})

    def leave(self, talk: Talk) -> None:
        """The host shows another conversation: this one is watched no more.
        It stays saved."""
        talk.left = True
        if talk.watch is not None:
            talk.watch.cancel()
            talk.watch = None
        if not talk.busy:
            self.talks.pop(str(talk.ctx.session_id), None)

    async def tasks(self, talk: Talk) -> list[BackgroundTask]:
        """How each background task of the conversation is now."""
        return await self.agent.background(talk.ctx)

    async def stop_task(self, talk: Talk, kind: BackgroundType, task_id: str) -> None:
        """Stop one background task. No turn starts for it: the next one tells the model."""
        task = next((one for one in await self.tasks(talk) if (one.type, one.id) == (kind, task_id)), None)
        if task is None or task.state is not TaskStatus.RUNNING:
            raise ValueError("no such task runs")
        # Marked first: the watcher may see it stopped before the stop comes back.
        talk.stopped.add((kind, task_id))
        try:
            await self.agent.stop_background(talk.ctx, task)
        except BaseException:
            talk.stopped.discard((kind, task_id))
            raise

    def stop_subagent(self, talk: Talk, call_id: str) -> bool:
        """Stop one subagent; the turn goes on. In the background no turn starts for
        it: the next one tells the model. Whether it was working."""
        stopped = self.agent.stop_subagent(talk.ctx, call_id)
        # One that had ended already is not marked: its answer starts its turn.
        if stopped and call_id in talk.ctx.host_tasks:
            talk.stopped.add((BackgroundType.HOST, call_id))
        return stopped

    def to_background(self, talk: Talk) -> None:
        """Stop waiting for the command or the MCP call the turn runs: it goes on
        as a background task."""
        self.agent.send_to_background(talk.ctx)

    async def spans(self, talk: Talk) -> list[Sent]:
        """The turns of the conversation, the newest first, each with its spans."""
        if self.kept is None or self.writer is None:
            raise ValueError("spans need TracingMiddleware in the agent and a SQLite session store")
        kept, writer = self.kept, self.writer

        def read() -> list[Sent]:
            writer.force_flush()
            turns = kept.turns(self.user_id, str(talk.ctx.session_id))
            return [
                {**turn.model_dump(), "spans": [span.model_dump() for span in kept.spans(turn.trace_id)]}
                for turn in turns
            ]

        return await asyncio.to_thread(read)

    # -------- THE USER'S MEMORY -------------------------------------------------------
    async def facts(self) -> list[Fact]:
        """The user's facts, by name, each without its content."""
        return await self._memory().facts(self.user_id)

    async def fact(self, name: str) -> Fact | None:
        """One whole fact, or ``None`` when there is none with that name."""
        return await self._memory().read(self.user_id, name)

    def _memory(self) -> CoreMemory:
        """The memory, or a plain error the host shows."""
        if self.memory is None:
            raise ValueError("This agent has no memory: there are no facts to show.")
        return self.memory

    @staticmethod
    def waiting(ctx: RunContext) -> list[Sent]:
        """The calls that wait for the user, and for what."""
        return [
            {
                "call_id": record.id, "tool_name": record.tool_name, "parameters": record.parameters,
                "needs": "approval" if record.is_pending_approval else "answer",
            }
            for record in ctx.tool_state.records.values()
            if not record.is_consumed and (record.is_pending_approval or record.is_awaiting_input)
        ]

    # -------- THE TURN ----------------------------------------------------------------
    def _start(self, talk: Talk, text: str | None, begun: Begun | None = None) -> None:
        # A turn starts: whoever waited for a background task waits no more.
        watch, talk.watch = talk.watch, None
        if watch is not None:
            watch.cancel()
        talk.stopped &= BackgroundWatcher.expected(talk.ctx)
        talk.cancellation = begun[2] if begun is not None else CancellationToken()
        talk.job = asyncio.create_task(self._turn(talk, text, begun))

    def _go_on(self, talk: Talk) -> None:
        """After an answer: the turn goes on when no call still waits."""
        if not self.waiting(talk.ctx):
            self._start(talk, None)

    async def _turn(self, talk: Talk, text: str | None, begun: Begun | None = None) -> None:
        """One turn, told to who listens and saved when it ends. ``begun``: a
        turn the agent started by itself, followed from where it is."""
        ctx = talk.ctx
        ended: Sent = {"event_type": "stopped"}  # how the turn ended, told last
        calls = compactions = 0  # of every run of this turn
        runs: list[LoopState] = []  # each keeps what its compactions took out, for the store
        try:
            while True:
                # 1. One run of the agent.
                state = LoopState()
                events = self.agent.run_stream_events(
                    text, ctx, state=state, stream=True, deps=self.deps,
                    cancellation=talk.cancellation,
                )
                if begun is not None:
                    (events, state, _), begun = begun, None
                runs.append(state)
                async for event in events:
                    talk.tell(event)
                calls, compactions = calls + state.iteration, compactions + state.compactions
                # 2. Stopped: what was written meanwhile waits for the next message.
                if state.finish_reason == "cancelled":
                    return
                # 3. Written while it ran and not read yet: one more run reads it.
                if ctx.inbox:
                    text = None
                    continue
                # 4. Calls wait for the user, or the turn is done.
                if state.finish_reason == ReactLoop.WAITING:
                    ended = {"event_type": "waiting", "calls": self.waiting(ctx)}
                else:
                    message = state.message
                    ended = {
                        "event_type": "done", "finish_reason": state.finish_reason,
                        "text": state.text, "usage": state.usage.model_dump(mode="json"),
                        "model_calls": calls, "compactions": compactions,
                        # Compactions left before the conversation is at its maximum length.
                        "compactions_left": max(
                            0, setting.harness_session_compactions - ctx.compaction.compactions
                        ),
                        # The harness answered in the model's place: nothing streamed it.
                        "by_harness": message is not None and message.source == HARNESS_SOURCE,
                    }
                return
        except asyncio.CancelledError:
            # The server closes in the middle of the turn.
            self.agent.interrupt(ctx)
        except Exception as error:  # noqa: BLE001 — a failed turn must not kill the server
            ended = {"event_type": "failed", "error": str(error)}
        finally:
            try:
                await self.store.save(ctx, [message for run in runs for message in run.removed])
            except Exception as error:  # noqa: BLE001 — said, not hidden
                ended = {"event_type": "failed", "error": f"the conversation could not be saved: {error}"}
            # Background tasks still run: the one that ends starts its own turn.
            if BackgroundWatcher.expected(ctx) and talk.watch is None and not talk.left:
                talk.watch = asyncio.create_task(self._watch(talk))
            # Told after the save, with nothing left to wait: an answer can come at once.
            talk.tell(ended)
            # Written during the save and read by nobody: one more turn reads it. Only
            # after a turn that ended well: a stopped or failed one is not started again.
            if ended["event_type"] in ("done", "waiting"):
                asyncio.get_running_loop().call_soon(self._read_inbox, talk)

    def _read_inbox(self, talk: Talk) -> None:
        """Start the turn that reads what is written, unless one already runs."""
        if talk.ctx.inbox and not talk.busy:
            self._start(talk, None)

    async def _watch(self, talk: Talk) -> None:
        """Nothing runs and the conversation expects background tasks: one
        that ends starts the turn that tells the model."""
        with suppress(Exception):  # a failed watch must not kill the server
            async for task in BackgroundWatcher(self.agent).watch(talk.ctx):
                # 1. Still running at the last look: said, and nobody asks again.
                if task.state is TaskStatus.RUNNING:
                    talk.tell({
                        "event_type": "task_running", "type": task.type.value,
                        "id": task.id, "name": task.name,
                    })
                    continue
                # 2. Stopped by the user: no turn for it, the next message tells the model.
                if (task.type, task.id) in talk.stopped:
                    continue
                # 3. One ended: its turn starts, unless another turn told it meanwhile.
                state, cancellation = LoopState(), CancellationToken()
                events = self.agent.tell_background(
                    talk.ctx, state=state, stream=True, deps=self.deps, cancellation=cancellation
                )
                first = await anext(events, None)
                if first is None:
                    continue
                # 4. A turn began: it is followed as any other, and this wait is over.
                talk.tell(first)
                talk.watch = None
                self._start(talk, None, (events, state, cancellation))
                return
        talk.watch = None

    @staticmethod
    def own_store(agent_name: str) -> SQLiteSessionStore:
        """The file of the agent in the user's folder; only the user reads it."""
        name = re.sub(r"[^\w.-]+", "_", agent_name).strip("._") or "agent"
        file = setting.max_ai_home.expanduser() / "sessions" / f"{name}.db"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.parent.chmod(0o700)
        file.touch(mode=0o600)
        file.chmod(0o600)
        return SQLiteSessionStore(file)


def serve(
    agent: Agent,
    *,
    store: CoreSessionStore | None = None,
    user_id: str = "user",
    port: int = 8000,
    deps: t.Mapping[str, t.Any] | None = None,
    secrets: t.Mapping[str, str | None] | None = None,
) -> None:
    """Try ``agent`` over HTTP on this machine: ``serve(agent)``."""
    import uvicorn

    # Only this machine: there is no login.
    served = AgentServer(agent, store, user_id, deps=deps, secrets=secrets)
    uvicorn.run(served.app, host="127.0.0.1", port=port)
