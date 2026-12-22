"""One agent of ours, served over A2A: others send it messages and it answers."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import typing as t
import weakref
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager, suppress
from urllib.parse import urlsplit

from a2a.helpers.proto_helpers import get_data_parts, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Message,
    TaskState,
)
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from ...agents.agent import Agent
from ...background import BackgroundWatcher
from ...base.loop import LoopState
from ...base.sandbox import TaskStatus
from ...base.secret import A2ASecret
from ...base.session_store import CoreSessionStore, validate_id
from ...capabilities.a2a import A2AAgentConfig
from ...capabilities.loop import ReactLoop
from ...capabilities.tools.ask_user import AskUserTool
from ...capabilities.tools.todos import WriteTodosTool
from ...config import setting
from ...core.ids import short_id
from ...core.inputs.message import InputMessage
from ...core.tool.dispatcher import ToolDispatcher
from ...errors.a2a import A2AConfigError
from ...types.run_context import RunContext
from ...types.tool_call import ToolCallRecord
from ..server import AgentServer

logger = logging.getLogger(__name__)


class NotHeard(Exception):
    """A message that is refused. Its text is for who sent it."""


class A2AServer(AgentExecutor):
    """``agent`` for other agents: ``uvicorn.run(A2AServer(agent, url, secret=...).app)``,
    or ``api.mount("/travel", server.app)``. What it may do is its own policy's to
    say: who calls can never approve a tool. Every caller is the same user to it."""

    VERSION: t.ClassVar[str] = "1"
    DENIALS: t.ClassVar[int] = 5  # times a turn goes on after calls that needed approval
    NO_APPROVAL: t.ClassVar[str] = "this agent was not given permission for it, and nobody here can give it."
    ONLY: t.ClassVar[str] = "Only text and data are read here: no files, images or links."
    FAILED: t.ClassVar[str] = "The agent failed and did not finish."
    NO_ANSWER: t.ClassVar[str] = "The agent ended without an answer."

    def __init__(
        self, agent: Agent, url: str, *, secret: A2ASecret | None = None,
        skills: Mapping[str, str] | None = None, store: CoreSessionStore | None = None,
        user_id: str = "a2a", deps: Mapping[str, t.Any] | None = None,
        secrets: Mapping[str, str | None] | None = None,
    ) -> None:
        self.agent = agent
        self.secret = secret  # what a caller must send; None: only for this machine
        self.deps = deps  # given to the agent in every turn, as they are
        self.secrets = {name: value for name, value in (secrets or {}).items() if value}  # ours and the agent's
        self.store = store or AgentServer.own_store(agent.name)  # the conversations
        self.user_id = validate_id("user_id", user_id)
        self._asked: dict[str, str] = {}  # conversation -> the task whose question waits
        # One message at a time in each conversation.
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        # 1. The address others use; with "/" at the end: a redirect is not followed.
        self.url = A2AAgentConfig.address(url) + "/"
        if secret is None and urlsplit(self.url).hostname not in A2AAgentConfig.LOCAL:
            raise A2AConfigError("An agent others can reach needs a secret: only localhost goes without one.")
        if secret is not None:
            secret.headers(self.secrets)  # its value is missing: said now, not at the first call
        # 2. The card is for anyone to read; a message needs the secret. It names one skill at least.
        card = self.card(skills or {agent.name: agent.description})
        self._handler = DefaultRequestHandlerV2(self, InMemoryTaskStore(), card)
        (talk,) = create_jsonrpc_routes(self._handler, "/")
        talk.app = self.guard(talk.app)
        self.app = Starlette(routes=[*create_agent_card_routes(card), talk], lifespan=self._life)

    async def close(self) -> None:
        """Stop what still runs, then close the agent."""
        await self._handler.aclose()
        await self.agent.close()

    @asynccontextmanager
    async def _life(self, _: Starlette) -> AsyncGenerator[None]:
        # Served alone it closes by itself; mounted in an API, the API calls close().
        yield
        await self.close()

    # -------- WHO MAY CALL ------------------------------------------------------------
    def guard(self, app: ASGIApp) -> ASGIApp:
        """``app`` only for who sends the secret. Without a secret, only for
        this same machine and never for a web page."""

        async def guarded(scope: Scope, receive: Receive, send: Send) -> None:
            headers = Request(scope).headers
            if self.secret is None:
                # Where it really comes from: the address we tell may not be the one it listens on.
                host, _ = scope.get("client") or ("", 0)
                allowed = host in A2AAgentConfig.LOCAL and "origin" not in headers
            else:
                ((name, value),) = self.secret.headers(self.secrets).items()
                allowed = hmac.compare_digest(headers.get(name, "").encode(), value.encode())
            if not allowed:
                await JSONResponse({"error": "unauthorized"}, status_code=401)(scope, receive, send)
                return
            await app(scope, receive, send)

        return guarded

    def card(self, skills: Mapping[str, str]) -> AgentCard:
        """What others read about the agent: what it is, what it can do and what it reads."""
        card = AgentCard(
            name=self.agent.name, description=self.agent.description, version=self.VERSION,
            supported_interfaces=[
                AgentInterface(url=self.url, protocol_binding="JSONRPC", protocol_version="1.0")
            ],
            capabilities=AgentCapabilities(streaming=False),
            default_input_modes=["text/plain", "application/json"],
            default_output_modes=["text/plain"],
            skills=[
                AgentSkill(id=name, name=name, description=what, tags=[name]) for name, what in skills.items()
            ],
        )
        # How to say who they are: the kind of secret, never its value or its name here.
        if self.secret is not None:
            scheme = card.security_schemes["token"]
            if self.secret.type == "bearer":
                scheme.http_auth_security_scheme.scheme = "bearer"
            else:
                scheme.api_key_security_scheme.location = "header"
                scheme.api_key_security_scheme.name = self.secret.header or ""
            card.security_requirements.add().schemes["token"].SetInParent()
        return card

    # -------- ONE MESSAGE -------------------------------------------------------------
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """The SDK calls this for each message: one turn of the agent, and how it ended."""
        message, talk_id = t.cast("Message", context.message), context.context_id or ""
        if context.current_task is None:
            await event_queue.enqueue_event(new_task_from_user_message(message))
        task = TaskUpdater(event_queue, context.task_id or "", talk_id)
        # Its run is told at once: who calls puts it in its trace, however this ends.
        run_id = short_id()
        await task.update_status(TaskState.TASK_STATE_WORKING, metadata={A2AAgentConfig.RUN: run_id})
        # 1. The turn, after any other of the same conversation.
        try:
            said = self.read(message)
            async with self._locks.setdefault(talk_id, asyncio.Lock()):
                # Only the task that asked is answered; after a restart nobody knows which one it was.
                owner = self._asked.get(talk_id)
                asks, text = await self.turn(
                    talk_id, said, answering=owner in (None, context.task_id), source_id=self.source(message),
                    run_id=run_id,
                )
                self._asked.pop(talk_id, None)
                if asks:
                    self._asked[talk_id] = context.task_id or ""
        except NotHeard as error:
            await task.reject(task.new_agent_message([new_text_part(str(error))]))
            return
        except Exception:  # noqa: BLE001 — a failed turn must not stop the server
            # Why it failed stays in our log: it may name what is ours.
            logger.exception("A turn over A2A failed")
            await task.failed(task.new_agent_message([new_text_part(self.FAILED)]))
            return
        # 2. It asks something: the next message of the task is the answer.
        if asks:
            await task.requires_input(task.new_agent_message([new_text_part(text)]))
            return
        # 3. It answered.
        await task.add_artifact([new_text_part(text or self.NO_ANSWER)], name="answer")
        await task.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """The task is said to be cancelled; the SDK then cancels ``execute``, which ends the turn."""
        await TaskUpdater(event_queue, context.task_id or "", context.context_id or "").cancel()

    @classmethod
    def read(cls, message: Message) -> str:
        """What was said, in its order: text and data only, anything else is refused."""
        said: list[str] = []
        for part in message.parts:
            if part.HasField("text"):
                said.append(part.text)
            elif part.HasField("data"):
                said += [json.dumps(data, ensure_ascii=False) for data in get_data_parts([part])]
            else:
                raise NotHeard(cls.ONLY)
        return "\n".join(said)

    @staticmethod
    def source(message: Message) -> str | None:
        """The run that calls, when it says one. It is only for the trace: one
        that is not an id is left out, and the message is still heard."""
        given = message.metadata.fields.get(A2AAgentConfig.SOURCE)
        try:
            return validate_id("source_id", given.string_value) if given is not None else None
        except ValueError:
            return None

    async def turn(
        self, talk_id: str, said: str, *, answering: bool = False, source_id: str | None = None,
        run_id: str | None = None,
    ) -> tuple[bool, str]:
        """One turn of the conversation, saved however it ends. Whether it
        asks something, and its question or its answer. ``answering``: it was
        said to a task that waits, so it may be the answer to its question.
        ``source_id``: the run of the agent that calls; ``run_id``: this one's."""
        # 1. The conversation: the one saved, or a new one.
        try:
            validate_id("context_id", talk_id)
        except ValueError as error:
            raise NotHeard(str(error)) from error
        ctx = await self.store.load(self.user_id, talk_id)
        ctx = ctx or RunContext(user_id=self.user_id, session_id=talk_id)
        ctx.source_id, ctx.run_id = source_id, run_id or ctx.run_id
        if ctx.compaction.compactions >= setting.harness_session_compactions:
            raise NotHeard(AgentServer.FULL)
        await self.hear(ctx, said, answering)
        # 2. The agent works, with the keys of this server.
        runs: list[LoopState] = []  # each keeps what its compactions took out, for the store
        try:
            if self.secrets:
                await self.agent.use_secrets(self.secrets)
            asked = await self.work(ctx, runs)
        except BaseException:
            # Failed or cancelled: every open call gets its answer, so the conversation can go on.
            ctx.inbox.clear()
            ToolDispatcher.close_interrupted(ctx)
            raise
        finally:
            # A cancel that comes now waits: the turn is saved before the next one loads it.
            saving = asyncio.create_task(self.store.save(ctx, [m for run in runs for m in run.removed]))
            try:
                await asyncio.shield(saving)
            except asyncio.CancelledError:
                while not saving.done():
                    with suppress(asyncio.CancelledError):  # cancelled again: it still waits
                        await asyncio.wait({saving})
                if (error := saving.exception()) is not None:
                    logger.error("A cancelled turn could not be saved", exc_info=error)
                raise
        return bool(asked), asked or runs[-1].text

    async def hear(self, ctx: RunContext, said: str, answering: bool) -> None:
        """What was said goes in ``ctx``: as the answer to what the task had
        asked, else as a message. A question of another task, one that was
        cancelled, is closed by the loop without an answer."""
        if not said.strip():
            raise NotHeard(InputMessage.EMPTY)
        asked = [r for r in ctx.tool_state.records.values() if r.is_awaiting_input] if answering else []
        # 1. Nothing was asked: it is a message.
        if not asked:
            try:
                await self.agent.say(ctx, said)
            except ValueError as error:
                raise NotHeard(str(error)) from error
        # 2. One text for all the questions: the model tells them apart.
        for record in asked:
            answers: dict[str, str | list[str]] = {q["question"]: said for q in record.parameters["questions"]}
            record.store_result(AskUserTool.answer(record, answers))

    async def work(self, ctx: RunContext, runs: list[LoopState]) -> str:
        """Run the agent until it answers or asks. Its question, or nothing."""
        denied = 0
        runs.append(LoopState())
        events = self.agent.run_stream_events(None, ctx, state=runs[-1], deps=self.deps)
        while True:
            async for _ in events:
                pass
            waits = runs[-1].finish_reason == ReactLoop.WAITING
            if waits:
                records = list(ctx.tool_state.records.values())
                # 1. A call that needs approval is denied: its own policy did not allow it.
                refused = [record for record in records if record.is_pending_approval]
                for record in refused:
                    record.reject(self.NO_APPROVAL)
                # 2. A plan is accepted: each of its calls is still checked.
                for record in records:
                    if record.is_awaiting_input and record.tool_name == WriteTodosTool.TOOL_NAME:
                        record.store_result(WriteTodosTool.answer(record, ctx, accepted=True))
                # 3. A question goes back to who called.
                asked = [record for record in records if record.is_awaiting_input]
                if asked:
                    return "\n\n".join(map(self.question, asked))
                denied += bool(refused)
                if denied > self.DENIALS:
                    raise RuntimeError("the agent keeps calling tools that need approval")
            # 4. It answered, and nothing it left running ended: that is the answer.
            elif not await self.ended(ctx):
                return ""
            # 5. The turn goes on, or another one tells the model what ended.
            runs.append(LoopState())
            events = (
                self.agent.run_stream_events(None, ctx, state=runs[-1], deps=self.deps) if waits
                else self.agent.tell_background(ctx, state=runs[-1], deps=self.deps)
            )

    async def ended(self, ctx: RunContext) -> bool:
        """Wait for a background task of the conversation to end; False when
        there is none, or the last look found it still running."""
        async for task in BackgroundWatcher(self.agent).watch(ctx):
            return task.state is not TaskStatus.RUNNING
        return False

    @staticmethod
    def question(record: ToolCallRecord) -> str:
        """What ``ask_user`` asks, as text: each question and its options."""
        lines: list[str] = []
        for asked in t.cast("list[dict[str, t.Any]]", record.parameters["questions"]):
            lines.append(asked["question"])
            options: list[dict[str, str]] = asked.get("options") or []
            for option in options:
                what = option.get("description")
                lines.append(f"- {option['label']}" + (f": {what}" if what else ""))
        return "\n".join(lines)
