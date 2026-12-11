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
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .agents.agent import Agent
from .background import BackgroundTask, BackgroundType, BackgroundWatcher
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
from .core.model.session import SessionInfo
from .core.tool.dispatcher import ToolDispatcher
from .types.run_context import RunContext

if t.TYPE_CHECKING:
    from opentelemetry.sdk.trace import SpanProcessor

    from .capabilities.middleware.span_store import SQLiteSpanExporter

Sent = dict[str, t.Any]  # something said as JSON
Told = CoreEvent | Sent  # what who listens is told: an event, or how the turn ended
Begun = tuple[t.AsyncIterator[CoreEvent], LoopState]  # a turn the agent started by itself


@dataclass
class Talk:
    """One conversation while the server is up."""

    ctx: RunContext
    job: asyncio.Task[None] | None = None  # the turn that runs now
    watch: asyncio.Task[None] | None = None  # who waits for its background tasks
    listeners: list[asyncio.Queue[Told]] = field(default_factory=list[asyncio.Queue[Told]])
    # Tasks the user stopped, not told to the model yet.
    stopped: set[tuple[BackgroundType, str]] = field(default_factory=set[tuple[BackgroundType, str]])

    @property
    def busy(self) -> bool:
        return self.job is not None and not self.job.done()

    def tell(self, told: Told) -> None:
        for queue in self.listeners:
            queue.put_nowait(told)


class AgentServer:
    """The agent for a host: it runs the turns, saves the conversations,
    watches the background tasks and keeps the spans. A host in this process
    calls its methods; app gives the same over HTTP."""

    def __init__(self, agent: Agent, store: CoreSessionStore | None = None, user_id: str = "user") -> None:
        self.agent = agent
        # No store given: always SQLite, so the conversations and their spans are kept.
        self.store = store or self.own_store(agent.name)
        self.user_id = validate_id("user_id", user_id)
        self.talks: dict[str, Talk] = {}
        self.kept: SQLiteSpanExporter | None = None  # where the spans are read from
        self.writer: SpanProcessor | None = None  # what writes them
        at = "/sessions/{session_id}"
        # Only by this machine's own names: a page that points its name here is refused.
        hosts = Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
        self.app = Starlette(lifespan=self._life, exception_handlers={ValueError: self._bad}, middleware=[hosts], routes=[
            Route("/sessions", self._sessions),
            Route(at, self._history),
            Route(at, self._delete, methods=["DELETE"]),
            Route(f"{at}/messages", self._message, methods=["POST"]),
            Route(f"{at}/events", self._events),
            Route(f"{at}/approve", self._approve, methods=["POST"]),
            Route(f"{at}/answer", self._answer, methods=["POST"]),
            Route(f"{at}/stop", self._stop, methods=["POST"]),
            Route(f"{at}/spans", self._spans),
            Route(f"{at}/tasks", self._tasks),
            Route(f"{at}/tasks/stop", self._stop_task, methods=["POST"]),
            Route(f"{at}/background", self._background, methods=["POST"]),
        ])

    # -------- START AND END -----------------------------------------------------------
    def start(self) -> None:
        """Keep the spans of every turn in the file of the conversations:
        for an agent with ``TracingMiddleware`` and a SQLite store."""
        tracing = next((m for m in self.agent.middlewares if isinstance(m, TracingMiddleware)), None)
        if tracing is None or not isinstance(self.store, SQLiteSessionStore):
            return
        try:
            from .capabilities.middleware.span_store import SQLiteSpanExporter
        except ImportError:
            return  # opentelemetry-sdk is not installed: no spans are kept
        self.kept = SQLiteSpanExporter(self.store.path)
        self.writer = tracing.export_to(self.kept)

    async def close(self) -> None:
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

    @asynccontextmanager
    async def _life(self, app: Starlette) -> AsyncIterator[None]:
        self.start()
        try:
            yield
        finally:
            await self.close()

    # -------- WHAT A HOST CALLS ---------------------------------------------------------
    async def open(self, session_id: str) -> Talk:
        """The conversation with that id: the one open, the one saved, or a
        new one. Its ``ctx`` is the history."""
        validate_id("session_id", session_id)
        if session_id not in self.talks:
            ctx = await self.store.load(self.user_id, session_id)
            # Two requests may load at once: the first to finish is the one kept.
            self.talks.setdefault(session_id, Talk(ctx or RunContext(user_id=self.user_id, session_id=session_id)))
        talk = self.talks[session_id]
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
        """What the user says. A turn that runs reads it at its next step."""
        if not text.strip():
            raise ValueError("text is needed")
        if talk.busy:
            talk.ctx.inbox.append(text)
        else:
            self._start(talk, text)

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
        # 1. A turn runs: it is cancelled, and it closes its own calls.
        if talk.job is not None and talk.busy:
            talk.job.cancel()
            with suppress(asyncio.CancelledError):
                await talk.job
            return
        # 2. None runs but calls wait: closed as those of a stopped turn, and saved.
        if self.waiting(talk.ctx):
            ToolDispatcher.close_interrupted(talk.ctx)
            talk.ctx.messages.append(UserMessage(
                source=HARNESS_SOURCE, content=f"{HARNESS_TAG} {harness.TURN_INTERRUPTED}"
            ))
            await self.store.save(talk.ctx)
            talk.tell({"event_type": "stopped"})

    def leave(self, talk: Talk) -> None:
        """The host shows another conversation: this one is watched no more.
        It stays saved."""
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

    def to_background(self, talk: Talk) -> None:
        """Stop waiting for the command the turn runs: it goes on as a background task."""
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

    # -------- THE SAME, OVER HTTP -------------------------------------------------------
    async def _sessions(self, request: Request) -> Response:
        self._no_page(request)
        return JSONResponse({"sessions": [info.model_dump(mode="json") for info in await self.sessions()]})

    async def _history(self, request: Request) -> Response:
        """The conversation as it is kept: its messages, todos, summary and the rest."""
        talk = await self._talk(request)
        return JSONResponse(talk.ctx.model_dump(mode="json"))

    async def _delete(self, request: Request) -> Response:
        return JSONResponse({"deleted": await self.delete(await self._talk(request))})

    async def _message(self, request: Request) -> Response:
        talk, body = await self._talk(request), await self._body(request)
        text = body.get("text")
        self.send(talk, text if isinstance(text, str) else "")
        return JSONResponse({"session_id": talk.ctx.session_id}, status_code=202)

    async def _events(self, request: Request) -> Response:
        talk = await self._talk(request)

        async def told() -> AsyncIterator[dict[str, str]]:
            async for said in self.listen(talk):
                sent = said.model_dump(mode="json") if isinstance(said, CoreEvent) else said
                yield {"event": sent["event_type"], "data": json.dumps(sent)}

        return EventSourceResponse(told())

    async def _approve(self, request: Request) -> Response:
        talk, body = await self._talk(request), await self._body(request)
        # This once only: no rule is kept over HTTP.
        await self.approve(talk, str(body.get("call_id")), body.get("approve") is True)
        return JSONResponse({"waiting": self.waiting(talk.ctx)}, status_code=202)

    async def _answer(self, request: Request) -> Response:
        talk, body = await self._talk(request), await self._body(request)
        given, comment = body.get("answers"), body.get("comment")
        self.answer(
            talk, str(body.get("call_id")),
            t.cast("dict[str, str | list[str]]", given) if isinstance(given, dict) else None,
            accept=body.get("accept") is True, comment=comment if isinstance(comment, str) else None,
        )
        return JSONResponse({"waiting": self.waiting(talk.ctx)}, status_code=202)

    async def _stop(self, request: Request) -> Response:
        await self.stop(await self._talk(request))
        return JSONResponse({"stopped": True})

    async def _spans(self, request: Request) -> Response:
        return JSONResponse({"turns": await self.spans(await self._talk(request))})

    async def _tasks(self, request: Request) -> Response:
        found = await self.tasks(await self._talk(request))
        return JSONResponse({"tasks": [
            {"type": task.type.value, "id": task.id, "state": task.state.value, "name": task.name}
            for task in found
        ]})

    async def _stop_task(self, request: Request) -> Response:
        talk, body = await self._talk(request), await self._body(request)
        await self.stop_task(talk, BackgroundType(body.get("type")), str(body.get("id")))
        return JSONResponse({"stopped": True})

    async def _background(self, request: Request) -> Response:
        self.to_background(await self._talk(request))
        return JSONResponse({"sent": True})

    # -------- THE TURN ----------------------------------------------------------------
    def _start(self, talk: Talk, text: str | None, begun: Begun | None = None) -> None:
        # A turn starts: whoever waited for a background task waits no more.
        watch, talk.watch = talk.watch, None
        if watch is not None:
            watch.cancel()
        talk.stopped &= BackgroundWatcher.expected(talk.ctx)
        talk.job = asyncio.create_task(self._turn(talk, text, begun))

    def _go_on(self, talk: Talk) -> None:
        """After an answer: the turn goes on when no call still waits."""
        if not self.waiting(talk.ctx):
            self._start(talk, None)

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
                    talk.tell(event)
                # 2. Written while it ran and not read yet: one more run reads it.
                if ctx.inbox:
                    text = None
                    continue
                # 3. Calls wait for the user, or the turn is done.
                if state.finish_reason == ReactLoop.WAITING:
                    ended = {"event_type": "waiting", "calls": self.waiting(ctx)}
                else:
                    message = state.message
                    ended = {
                        "event_type": "done", "finish_reason": state.finish_reason,
                        "text": state.text, "usage": state.usage.model_dump(mode="json"),
                        "model_calls": state.iteration, "compactions": state.compactions,
                        # The harness answered in the model's place: nothing streamed it.
                        "by_harness": message is not None and message.source == HARNESS_SOURCE,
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
            try:
                await self.store.save(ctx)
            except Exception as error:  # noqa: BLE001 — said, not hidden
                ended = {"event_type": "failed", "error": f"the conversation could not be saved: {error}"}
            # Background tasks still run: the one that ends starts its own turn.
            if BackgroundWatcher.expected(ctx) and talk.watch is None:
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
                state = LoopState()
                events = self.agent.tell_background(talk.ctx, state=state, stream=True)
                first = await anext(events, None)
                if first is None:
                    continue
                # 4. A turn began: it is followed as any other, and this wait is over.
                talk.tell(first)
                talk.watch = None
                self._start(talk, None, (events, state))
                return
        talk.watch = None

    # -------- HELPERS -----------------------------------------------------------------
    async def _talk(self, request: Request) -> Talk:
        self._no_page(request)
        return await self.open(request.path_params["session_id"])

    @staticmethod
    def _no_page(request: Request) -> None:
        """A browser says which page asks. No page is served here, so none is answered."""
        if "origin" in request.headers:
            raise ValueError("requests from a web page are not taken")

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
        return JSONResponse({"error": str(error)}, status_code=400)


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
