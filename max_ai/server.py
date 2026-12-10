"""A small HTTP server to try an agent: send a message, watch what happens,
approve, answer, stop, and read the spans of each turn.

For testing only: one agent, one user, on this machine. It has no login and
changes no permissions or settings; those are the host's (the CLI, or yours).
"""

from __future__ import annotations

import asyncio
import json
import re
import typing as t
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field

from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .agents.agent import Agent
from .background import BackgroundWatcher
from .base.loop import LoopState
from .base.sandbox import TaskStatus
from .base.session_store import CoreSessionStore, validate_id
from .capabilities.loop import ReactLoop
from .capabilities.middleware import TracingMiddleware
from .capabilities.session_store.sqlite import SQLiteSessionStore
from .capabilities.tools.ask_user import AskUserTool
from .capabilities.tools.todos import WriteTodosTool
from .config import setting
from .core.event_type import CoreEvent, ModelCallEvent, ToolCallResponseEvent
from .core.harness import messages as harness
from .core.messages import HARNESS_SOURCE, HARNESS_TAG, UserMessage
from .core.tool.dispatcher import ToolDispatcher
from .types.run_context import RunContext

if t.TYPE_CHECKING:
    from opentelemetry.sdk.trace import SpanProcessor

    from .capabilities.middleware.span_store import SQLiteSpanExporter

Sent = dict[str, t.Any]  # one thing told to who listens: an event, as JSON
Begun = tuple[t.AsyncIterator[CoreEvent], LoopState]  # a turn the agent started by itself


@dataclass
class Talk:
    """One conversation while the server is up."""

    ctx: RunContext
    job: asyncio.Task[None] | None = None  # the turn that runs now
    watch: asyncio.Task[None] | None = None  # who waits for its background tasks
    listeners: list[asyncio.Queue[Sent]] = field(default_factory=list[asyncio.Queue[Sent]])

    @property
    def busy(self) -> bool:
        return self.job is not None and not self.job.done()

    def tell(self, sent: Sent) -> None:
        for queue in self.listeners:
            queue.put_nowait(sent)


class AgentServer:
    """The agent behind a few HTTP routes. ``app`` is what a server runs."""

    def __init__(self, agent: Agent, store: CoreSessionStore | None = None, user_id: str = "user") -> None:
        self.agent = agent
        # No store given: always SQLite, so the conversations and their spans are kept.
        self.store = store or self.own_store(agent.name)
        self.user_id = validate_id("user_id", user_id)
        self.talks: dict[str, Talk] = {}
        self.kept: SQLiteSpanExporter | None = None  # where the spans are read from
        self.writer: SpanProcessor | None = None  # what writes them
        at = "/sessions/{session_id}"
        self.app = Starlette(lifespan=self._life, exception_handlers={ValueError: self._bad}, routes=[
            Route(f"{at}/messages", self.message, methods=["POST"]),
            Route(f"{at}/events", self.events),
            Route(f"{at}/approve", self.approve, methods=["POST"]),
            Route(f"{at}/answer", self.answer, methods=["POST"]),
            Route(f"{at}/stop", self.stop, methods=["POST"]),
            Route(f"{at}/spans", self.spans),
        ])

    # -------- START AND END -----------------------------------------------------------
    @asynccontextmanager
    async def _life(self, app: Starlette) -> AsyncIterator[None]:
        self._keep_spans()
        try:
            yield
        finally:
            # 1. No turn is left running; what it did is saved by the turn itself.
            for talk in self.talks.values():
                for running in (talk.watch, talk.job):
                    if running is not None:
                        running.cancel()
                        with suppress(asyncio.CancelledError):
                            await running
            # 2. The spans still waiting are written, then the agent is closed.
            if self.writer is not None:
                self.writer.shutdown()
            await self.agent.close()

    def _keep_spans(self) -> None:
        """Keep the spans of every turn in the file of the conversations:
        for an agent with ``TracingMiddleware`` and a SQLite store."""
        tracing = next((m for m in self.agent.middlewares if isinstance(m, TracingMiddleware)), None)
        if tracing is None or not isinstance(self.store, SQLiteSessionStore):
            return
        from .capabilities.middleware.span_store import SQLiteSpanExporter

        self.kept = SQLiteSpanExporter(self.store.path)
        self.writer = tracing.export_to(self.kept)

    # -------- ROUTES ------------------------------------------------------------------
    async def message(self, request: Request) -> Response:
        """What the user says. A turn that runs reads it at its next step."""
        talk, body = await self._talk(request), await self._body(request)
        text = body.get("text")
        if not isinstance(text, str) or not text.strip():
            return self._refused("text is needed")
        if talk.busy:
            talk.ctx.inbox.append(text)
        else:
            self._start(talk, text)
        return JSONResponse({"session_id": talk.ctx.session_id}, status_code=202)

    async def events(self, request: Request) -> Response:
        """What happens in the conversation from now on, as it happens."""
        talk = await self._talk(request)
        queue: asyncio.Queue[Sent] = asyncio.Queue()
        talk.listeners.append(queue)

        async def told() -> AsyncIterator[dict[str, str]]:
            try:
                # Calls that already wait are told first: who arrives late can still answer.
                if not talk.busy and (waiting := self._waiting(talk.ctx)):
                    yield {"event": "waiting", "data": json.dumps({"calls": waiting})}
                while True:
                    sent = await queue.get()
                    yield {"event": sent["event_type"], "data": json.dumps(sent)}
            finally:
                talk.listeners.remove(queue)

        return EventSourceResponse(told())

    async def approve(self, request: Request) -> Response:
        """Approve or deny one call that waits; this once only."""
        talk, body = await self._talk(request), await self._body(request)
        record = talk.ctx.tool_state.records.get(str(body.get("call_id")))
        if talk.busy or record is None or not record.is_pending_approval:
            return self._refused("no such call waits for approval")
        if body.get("approve") is True:
            await self.agent.approve(talk.ctx, record.id)
        else:
            record.reject()
        return self._go_on(talk)

    async def answer(self, request: Request) -> Response:
        """Answer one call that asks: ``answers`` by question, or ``accept`` for a plan."""
        talk, body = await self._talk(request), await self._body(request)
        record = talk.ctx.tool_state.records.get(str(body.get("call_id")))
        if talk.busy or record is None or not record.is_awaiting_input:
            return self._refused("no such call waits for an answer")
        if record.tool_name == WriteTodosTool.TOOL_NAME:
            comment = body.get("comment")
            result = WriteTodosTool.answer(
                record, talk.ctx, body.get("accept") is True, comment if isinstance(comment, str) else None
            )
        else:
            given = body.get("answers")
            answers = t.cast("dict[str, str | list[str]]", given) if isinstance(given, dict) else {}
            result = AskUserTool.answer(record, answers)
        record.store_result(result)
        return self._go_on(talk)

    async def stop(self, request: Request) -> Response:
        """Stop the turn that runs. What it did stays in the conversation."""
        talk = await self._talk(request)
        if talk.job is not None and talk.busy:
            talk.job.cancel()
            with suppress(asyncio.CancelledError):
                await talk.job
        return JSONResponse({"stopped": True})

    async def spans(self, request: Request) -> Response:
        """The turns of the conversation, the newest first, each with its spans."""
        talk = await self._talk(request)
        if self.kept is None or self.writer is None:
            return self._refused("spans need TracingMiddleware in the agent and a SQLite session store", 404)
        kept, writer = self.kept, self.writer

        def read() -> list[Sent]:
            writer.force_flush()
            turns = kept.turns(self.user_id, str(talk.ctx.session_id))
            return [
                {**turn.model_dump(), "spans": [span.model_dump() for span in kept.spans(turn.trace_id)]}
                for turn in turns
            ]

        return JSONResponse({"turns": await asyncio.to_thread(read)})

    # -------- THE TURN ----------------------------------------------------------------
    def _start(self, talk: Talk, text: str | None, begun: Begun | None = None) -> None:
        # A turn starts: whoever waited for a background task waits no more.
        watch, talk.watch = talk.watch, None
        if watch is not None:
            watch.cancel()
        talk.job = asyncio.create_task(self._turn(talk, text, begun))

    def _go_on(self, talk: Talk) -> Response:
        """After an answer: the turn goes on when no call still waits."""
        waiting = self._waiting(talk.ctx)
        if not waiting:
            self._start(talk, None)
        return JSONResponse({"waiting": waiting}, status_code=202)

    async def _turn(self, talk: Talk, text: str | None, begun: Begun | None = None) -> None:
        """One turn, told to who listens and saved as it goes. ``begun``: a
        turn the agent started by itself, followed from where it is."""
        ctx = talk.ctx
        ended: Sent = {"event_type": "stopped"}  # how the turn ended, told last
        try:
            while True:
                # 1. One run of the agent; saved at the model call after tools answered.
                state, answered = LoopState(), False
                events = self.agent.run_stream_events(text, ctx, state=state, stream=True)
                if begun is not None:
                    (events, state), begun = begun, None
                async for event in events:
                    if isinstance(event, ToolCallResponseEvent):
                        answered = True
                    elif isinstance(event, ModelCallEvent) and answered:
                        answered = False
                        await self.store.save(ctx)
                    talk.tell(event.model_dump(mode="json"))
                # 2. Written while it ran and not read yet: one more run reads it.
                if ctx.inbox:
                    text = None
                    continue
                # 3. Calls wait for the user, or the turn is done.
                if state.finish_reason == ReactLoop.WAITING:
                    ended = {"event_type": "waiting", "calls": self._waiting(ctx)}
                else:
                    ended = {
                        "event_type": "done", "finish_reason": state.finish_reason,
                        "text": state.text, "usage": state.usage.model_dump(mode="json"),
                    }
                return
        except asyncio.CancelledError:
            # Stopped: every open call gets its answer and the model is told.
            ToolDispatcher.close_interrupted(ctx)
            ctx.messages.append(UserMessage(
                source=HARNESS_SOURCE, content=f"{HARNESS_TAG} {harness.TURN_INTERRUPTED}"
            ))
        except Exception as error:  # noqa: BLE001 — a failed turn must not kill the server
            ended = {"event_type": "failed", "error": str(error)}
        finally:
            with suppress(Exception):
                await self.store.save(ctx)
            # Background tasks still run: the one that ends starts its own turn.
            if BackgroundWatcher.expected(ctx) and talk.watch is None:
                talk.watch = asyncio.create_task(self._watch(talk))
            # Told after the save, with nothing left to wait: an answer can come at once.
            talk.tell(ended)

    async def _watch(self, talk: Talk) -> None:
        """Nothing runs and the conversation expects background tasks: one
        that ends starts the turn that tells the model."""
        with suppress(Exception):  # a failed watch must not kill the server
            async for task in BackgroundWatcher(self.agent).watch(talk.ctx):
                # 1. Still running at the last look: said, and nobody asks again.
                if task.state is TaskStatus.RUNNING:
                    talk.tell({"event_type": "task_running", "id": task.id, "name": task.name})
                    continue
                # 2. One ended: its turn starts, unless another turn told it meanwhile.
                state = LoopState()
                events = self.agent.tell_background(talk.ctx, state=state, stream=True)
                first = await anext(events, None)
                if first is None:
                    continue
                # 3. A turn began: it is followed as any other, and this wait is over.
                talk.tell(first.model_dump(mode="json"))
                talk.watch = None
                self._start(talk, None, (events, state))
                return
        talk.watch = None

    # -------- HELPERS -----------------------------------------------------------------
    async def _talk(self, request: Request) -> Talk:
        """The conversation of the address: the one open, the one saved, or a new one."""
        session_id = validate_id("session_id", request.path_params["session_id"])
        if session_id not in self.talks:
            ctx = await self.store.load(self.user_id, session_id)
            self.talks[session_id] = Talk(ctx or RunContext(user_id=self.user_id, session_id=session_id))
        return self.talks[session_id]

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

    @staticmethod
    async def _body(request: Request) -> Sent:
        try:
            body = await request.json()
        except ValueError:
            return {}
        return t.cast("Sent", body) if isinstance(body, dict) else {}

    @classmethod
    async def _bad(cls, request: Request, error: Exception) -> Response:
        """An id that cannot be a storage key."""
        return cls._refused(str(error))

    @staticmethod
    def _refused(why: str, status: int = 400) -> Response:
        return JSONResponse({"error": why}, status_code=status)

    @staticmethod
    def _waiting(ctx: RunContext) -> list[Sent]:
        """The calls that wait for the user, and for what."""
        return [
            {
                "call_id": record.id, "tool_name": record.tool_name, "parameters": record.parameters,
                "needs": "approval" if record.is_pending_approval else "answer",
            }
            for record in ctx.tool_state.records.values()
            if not record.is_consumed and (record.is_pending_approval or record.is_awaiting_input)
        ]


def serve(
    agent: Agent,
    *,
    store: CoreSessionStore | None = None,
    user_id: str = "user",
    port: int = 8000,
) -> None:
    """Try ``agent`` over HTTP on this machine: ``serve(agent)``."""
    import uvicorn

    # Only this machine: there is no login.
    uvicorn.run(AgentServer(agent, store, user_id).app, host="127.0.0.1", port=port)
