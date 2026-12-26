"""The web page of ``interface/webui`` over an ``AgentServer``: the page's own
routes and events, turned into the server's methods and back.

What the server has (the conversations, a message, its events, a stop, the
approvals and answers, the files of the sandbox) is answered here. Any other
route the page asks for gets 404 ``not_here``, and the page's ``mock.js``
answers it with example data until it exists. One agent, one user, on this
machine: there is no login.
"""

from __future__ import annotations

import inspect
import json
import posixpath
import shlex
import typing as t
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ...agents.agent import Agent
from ...base.sandbox import SandboxCore
from ...base.session_store import CoreSessionStore
from ...capabilities.tools.ask_user import AskUserTool
from ...capabilities.tools.todos import WriteTodosTool
from ...core.event_type import (
    CompactionEvent,
    CompactionStartEvent,
    ConnectionErrorEvent,
    CoreEvent,
    FatalErrorEvent,
    LoopNoticeEvent,
    ModelCallEvent,
    ModelResponseEvent,
    ModelRetryEvent,
    ModelStreamChunkEvent,
    QuotaWarningEvent,
    TodosEvent,
    ToolApprovalEvent,
    ToolCallEvent,
    ToolCallResponseEvent,
)
from ...core.harness.hook import HarnessLoopHook
from ...core.ids import short_id
from ...core.messages import HARNESS_SOURCE, AssistantMessage, Message, ToolMessage, UserMessage
from ...core.model.session import SessionInfo
from ...types.tool_call import ToolResult
from .server import AgentServer
from .talk import Sent, Talk, Told

PAGE = Path(__file__).parent.parent / "webui"  # the page's files
ASKS = {AskUserTool.TOOL_NAME, WriteTodosTool.TOOL_NAME}  # calls the page asks with a card, not a tool line
NOTES = (  # what the harness tells the model that the page shows too: a background task ended
    HarnessLoopHook.BACKGROUND_ENDED.partition("{")[0],
    HarnessLoopHook.TASK_ENDED.partition("{")[0],
)


class PageEvents:
    """What one page is told, turned from what the server tells. One per
    stream: it remembers the tool line that is open and whether the model's
    text came in pieces."""

    def __init__(self) -> None:
        self.open: str | None = None  # the call whose line runs now; the page draws one at a time
        self.calls: dict[str, tuple[str, dict[str, t.Any]]] = {}  # calls started while another ran
        self.streamed = False  # the model's text of this call came in pieces

    def turn(self, told: Told, state: Sent) -> list[Sent]:
        """The page's events for one thing the server told."""
        if isinstance(told, dict):
            return self.ended(told, state)
        return self.event(told)

    def ended(self, told: Sent, state: Sent) -> list[Sent]:
        """How a turn ended, calls that wait, a task that runs, or what the user said."""
        kind = told["event_type"]
        # 1. Said by the user, or a background task that still runs.
        if kind == "user":
            return [{"type": "user", "text": told["text"], "n": told["n"], "queued": False, "images": 0}]
        if kind == "task_running":
            return [{"type": "note", "text": f"Background task {told['id']} ({told['name']}) still runs."}]
        # 2. Calls wait for the user: their cards, and the turn rests until they are answered.
        self.open, self.calls = None, {}
        if kind == "waiting":
            return [{"type": "waiting", "calls": told["calls"]},
                    {"type": "turn_end", "status": "waiting", "summary": "", "state": state},
                    {"type": "idle", "state": state}]
        # 3. The turn is over: how it ended, then idle, which has the page list the conversations again.
        idle: Sent = {"type": "idle", "state": state}
        if kind == "done":
            said: list[Sent] = [{"type": "assistant", "text": told["text"]}] if told.get("by_harness") else []
            return [*said, {"type": "turn_end", "status": "done", "summary": "", "state": state}, idle]
        if kind == "stopped":
            return [{"type": "turn_end", "status": "interrupted", "summary": "", "state": state}, idle]
        return [{"type": "turn_end", "status": "error", "summary": str(told.get("error", "")), "state": state}, idle]

    def event(self, event: CoreEvent) -> list[Sent]:
        """One event of a turn; what the page has no place for is left out."""
        # 1. The model: a call, its text in pieces, its whole answer, a retry.
        if isinstance(event, ModelCallEvent):
            self.streamed = False
            return [{"type": "model_call"}]
        if isinstance(event, ModelStreamChunkEvent):
            if not event.chunk or event.is_final:
                return []
            self.streamed = True
            return [{"type": "text", "delta": event.chunk}]
        if isinstance(event, ModelResponseEvent):
            whole = [{"type": "assistant", "text": event.response}] if event.response and not self.streamed else []
            return [*whole, {"type": "block_end"}]
        if isinstance(event, ModelRetryEvent):
            return [{"type": "note", "text": f"Model call failed ({event.reason}); retrying in {event.delay:.0f}s "
                                             f"(attempt {event.attempt + 1} of {event.max_attempts})."}]
        # 2. The tools: a call starts, waits for approval, or ends; the list of todos.
        if isinstance(event, ToolCallEvent):
            return self.call(event)
        if isinstance(event, ToolApprovalEvent):
            return self.paused(event.tool_call_id)
        if isinstance(event, ToolCallResponseEvent):
            return self.answered(event.tool_call_id, event.tool_result)
        if isinstance(event, TodosEvent):
            return [{"type": "todos", "todos": [todo.model_dump() for todo in event.todos]}]
        # 3. Compaction, what is not connected, a background task that ended,
        #    and an error that stops the turn.
        if isinstance(event, CompactionStartEvent):
            return [{"type": "compaction_start"}]
        if isinstance(event, CompactionEvent):
            note = f"Context compacted: {event.tokens_before:,} → {event.tokens_after:,} tokens."
            return [{"type": "compaction", "note": note}] if event.changed else []
        if isinstance(event, (ConnectionErrorEvent, QuotaWarningEvent)):
            return [{"type": "note", "text": event.text}]
        if isinstance(event, LoopNoticeEvent) and event.message.startswith(NOTES):
            return [{"type": "note", "text": event.message.strip().splitlines()[0]}]
        if isinstance(event, FatalErrorEvent):
            return [{"type": "note", "text": f"{event.error_type}: {event.error_message}", "error": True}]
        return []

    def call(self, event: ToolCallEvent) -> list[Sent]:
        """A call starts: its line, unless another runs, then it is drawn whole when it ends."""
        if event.tool_name in ASKS:
            return []
        if self.open is None:
            self.open = event.tool_call_id
            return [{"type": "tool_start", "name": event.tool_name, "args": event.parameters}]
        self.calls[event.tool_call_id] = (event.tool_name, event.parameters)
        return []

    def paused(self, call_id: str) -> list[Sent]:
        """A call waits for approval: its line says so, and it starts again once approved."""
        if self.open != call_id:
            return []
        self.open = None
        return [{"type": "tool_end", "ok": True, "status": "waits for your approval", "output": ""}]

    def answered(self, call_id: str, result: ToolResult | None) -> list[Sent]:
        """A call ended: its open line closes, or one that waited is drawn whole."""
        if call_id == self.open:
            self.open = None
            return [{"type": "tool_end", **WebShapes.result(result)}]
        if call_id in self.calls:
            name, args = self.calls.pop(call_id)
            return [{"type": "tool", "name": name, "args": args, **WebShapes.result(result)}]
        return []


class WebShapes:
    """Our conversations in the shapes the page reads."""

    @staticmethod
    def result(result: ToolResult | None) -> Sent:
        """How a call ended, as its line shows it."""
        if result is None:
            return {"ok": False, "status": "no result", "output": ""}
        said = result.result if isinstance(result.result, str) else json.dumps(result.result, default=str)
        output = said if result.success else str(result.error or said or "")
        return {"ok": result.success, "status": "" if result.success else "failed", "output": output[-6000:]}

    @staticmethod
    def title(messages: t.Sequence[Message]) -> str:
        """The conversation's name: the first thing the user said."""
        first = next((m.text() for m in messages if isinstance(m, UserMessage) and m.source != HARNESS_SOURCE), "")
        return first.strip().splitlines()[0][:80] if first.strip() else ""

    @staticmethod
    def state(talk: Talk, model: str) -> Sent:
        """The conversation as the page's header, composer and meters read it."""
        ctx = talk.ctx
        return {
            "id": ctx.session_id, "title": WebShapes.title(ctx.messages), "cwd": "", "project": None,
            "busy": talk.busy, "stopping": False, "retry": None, "transport_notice": None, "elsewhere": False,
            "pinned": False, "archived": False, "image_max_bytes": 4_000_000, "model": model,
            "reasoning_effort": None, "efforts": [], "compaction": None, "progress_updates": False,
            "next_question": False, "suggestion_turn": None, "provider": "", "models_scope": "",
            "connection": "current", "account": None, "service": "", "context_tokens": 0, "context_window": None,
            "context_share": 0, "cost": "", "model_calls": 0, "since": None, "steer": True, "commands": 0,
            "items": len(ctx.messages), "undo_off": True, "queued": [], "queued_messages": [], "pending": {},
        }

    @staticmethod
    def row(info: SessionInfo, busy: bool) -> Sent:
        """A saved conversation as the sidebar lists it."""
        at = info.updated_at.timestamp()
        return {"id": info.session_id, "title": info.title, "updated": at, "asked": at, "project": "No project",
                "branch": "", "calls": info.message_count, "busy": busy, "pinned": False, "archived": False}

    @staticmethod
    def history(messages: t.Sequence[Message], busy: bool) -> list[Sent]:
        """The conversation as the page draws it: what the user said, the
        answers and the tool lines, each turn closed before the next one."""
        shown: list[Sent] = []
        calls: dict[str, Sent] = {}  # each tool line, until its result comes
        asked = 0
        for message in messages:
            at = message.created_at.timestamp()
            # 1. What the user said starts a turn; the harness's own messages are not shown.
            if isinstance(message, UserMessage):
                if message.source == HARNESS_SOURCE:
                    continue
                if shown and shown[-1]["type"] != "turn_end":
                    shown.append({"type": "turn_end", "status": "done", "summary": ""})
                shown.append({"type": "user", "text": message.text(), "n": asked, "queued": False, "images": 0,
                              "pictures": [], "at": at})
                asked += 1
            # 2. The model's answer and the calls it made.
            elif isinstance(message, AssistantMessage):
                if message.text().strip():
                    shown.append({"type": "assistant", "text": message.text(), "at": at})
                for call in message.tool_calls:
                    line: Sent = {"type": "tool", "name": call.tool_name, "args": call.parameters, "done": False,
                                  "ok": False, "status": "no result", "output": "", "at": at}
                    calls[call.id] = line
                    shown.append(line)
            # 3. A call's result, on its line.
            elif isinstance(message, ToolMessage) and (ended := calls.pop(message.tool_call_id, None)):
                said = message.text() if message.success else str(message.error or message.text())
                ended.update(done=True, ok=message.success, status="" if message.success else "failed",
                             output=said[-6000:])
        if shown and not busy and shown[-1]["type"] != "turn_end":
            shown.append({"type": "turn_end", "status": "done", "summary": ""})
        return shown


class WebPage:
    """The page and its routes over one ``AgentServer``."""

    PREVIEW_BYTES: t.ClassVar[int] = 2_000_000  # the most of a file the preview reads

    def __init__(self, server: AgentServer) -> None:
        self.server = server
        at = "/api/sessions/{session_id}"
        # Only by this machine's own names: a page that points its name here is refused.
        hosts = Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
        self.app = Starlette(
            lifespan=self._life,
            exception_handlers={ValueError: self._refused, PermissionError: self._forbidden}, middleware=[hosts], routes=[
                Route("/api/ping", self._ping),
                Route("/api/state", self._state),
                Route("/api/models", self._models),
                Route("/api/sessions", self._new, methods=["POST"]),
                Route(at, self._open),
                Route(f"{at}/models", self._models),
                Route(f"{at}/events", self._events),
                Route(f"{at}/message", self._message, methods=["POST"]),
                Route(f"{at}/interrupt", self._interrupt, methods=["POST"]),
                Route(f"{at}/delete", self._delete, methods=["POST"]),
                Route(f"{at}/approve", self._approve, methods=["POST"]),
                Route(f"{at}/answer", self._answer, methods=["POST"]),
                Route(f"{at}/file-info", self._file_info),
                Route(f"{at}/file-preview", self._file_preview),
                Route("/api/workbench/files", self._files),
                Route("/api/{rest:path}", self._not_here, methods=["GET", "POST"]),
                Mount("/", StaticFiles(directory=PAGE, html=True)),
            ])

    @asynccontextmanager
    async def _life(self, app: Starlette) -> AsyncIterator[None]:
        self.server.start()
        try:
            yield
        finally:
            await self.server.close()

    @property
    def model(self) -> str:
        return str(getattr(self.server.agent.client, "model", "") or "")

    # -------- THE CONVERSATIONS ---------------------------------------------------------
    async def _ping(self, request: Request) -> Response:
        """The page asks first: a server here answers, else it shows the example."""
        return JSONResponse({"max_ai": True, "build": "max_ai", "version": "0", "busy": False, "pid": 0})

    async def _state(self, request: Request) -> Response:
        """The sidebar and the new-conversation page: the saved conversations."""
        talks = self.server.talks
        rows = [WebShapes.row(info, info.session_id in talks and talks[info.session_id].busy)
                for info in await self.server.sessions()]
        return JSONResponse({
            "version": "0", "message_modes": ["steer", "queue"], "cwd": None, "home": "", "sessions": rows,
            "no_project": {"path": None, "name": "No project", "missing": False, "sessions": rows,
                           "count": len(rows), "archived": 0},
            "image_input_max": 20_000_000, "image_max_bytes": 4_000_000, "model": self.model,
            "reasoning_effort": None, "models_scope": "", "service": "", "connection": "current",
            "connection_names": {}, "projects": [], "projects_total": 0, "pinned": [], "trust": None,
            "project": None, "efforts": [], "default_efforts": [], "theme": "dark", "show_thinking": "full",
            "ready": True, "git": False,
        })

    async def _models(self, request: Request) -> Response:
        """The one model the agent uses: it is set in its code, not here."""
        return JSONResponse({"models": [self.model], "current": self.model, "models_scope": "",
                             "efforts": {self.model: []}})

    async def _new(self, request: Request) -> Response:
        """A new conversation: saved with its first message."""
        self._same_page(request)
        talk = await self.server.open(short_id())
        return JSONResponse({"id": talk.ctx.session_id, "state": WebShapes.state(talk, self.model)})

    async def _open(self, request: Request) -> Response:
        """One conversation: how it is now, and what was said in it."""
        talk = await self._talk(request)
        history = await self.server.history(talk)
        return JSONResponse({"state": WebShapes.state(talk, self.model),
                             "history": WebShapes.history(history, talk.busy),
                             "asset_ticket": "none", "asset_ticket_expires_in": 0})

    async def _events(self, request: Request) -> Response:
        """What happens in the conversation, as the page's events."""
        talk = await self._talk(request)
        page = PageEvents()

        async def told() -> AsyncIterator[dict[str, str]]:
            # 1. How it is now, then each thing as it happens.
            yield {"data": json.dumps({"type": "hello", "state": WebShapes.state(talk, self.model), "seq": 0})}
            try:
                async for said in self.server.listen(talk):
                    for sent in page.turn(said, WebShapes.state(talk, self.model)):
                        yield {"data": json.dumps(sent, default=str)}
            finally:
                # 2. The last page left it: nothing more starts by itself while nobody looks.
                if not talk.listeners:
                    self.server.leave(talk)

        return EventSourceResponse(told())

    async def _message(self, request: Request) -> Response:
        """What the user says. While a turn runs, the turn reads it at its next step."""
        talk, body = await self._talk(request, changing=True), await self._body(request)
        text = str(body.get("text") or "")
        asked = sum(isinstance(m, UserMessage) and m.source != HARNESS_SOURCE for m in talk.ctx.messages)
        self.server.send(talk, text)
        talk.tell({"event_type": "user", "text": text, "n": asked})
        return JSONResponse({"result": "started"})

    async def _interrupt(self, request: Request) -> Response:
        await self.server.stop(await self._talk(request, changing=True))
        return JSONResponse({"ok": True})

    async def _delete(self, request: Request) -> Response:
        return JSONResponse({"ok": await self.server.delete(await self._talk(request, changing=True))})

    async def _approve(self, request: Request) -> Response:
        """Approve or deny a call that waits, this once."""
        talk, body = await self._talk(request, changing=True), await self._body(request)
        await self.server.approve(talk, str(body.get("call_id")), body.get("approve") is True)
        return JSONResponse({"waiting": self.server.waiting(talk.ctx)})

    async def _answer(self, request: Request) -> Response:
        """Answer a call that asks: its questions, or a plan accepted or not."""
        talk, body = await self._talk(request, changing=True), await self._body(request)
        given, comment = body.get("answers"), body.get("comment")
        self.server.answer(
            talk, str(body.get("call_id")),
            t.cast("dict[str, str | list[str]]", given) if isinstance(given, dict) else None,
            accept=body.get("accept") is True, comment=comment if isinstance(comment, str) else None,
        )
        return JSONResponse({"waiting": self.server.waiting(talk.ctx)})

    # -------- THE FILES OF THE SANDBOX ----------------------------------------------------
    async def _files(self, request: Request) -> Response:
        """One folder of the conversation's workspace, as the Files panel lists it."""
        sid = request.query_params.get("session") or ""
        box = self._box()
        if box is None or not sid or request.query_params.get("root") == "session":
            return self._absent()
        await box.prepare()
        root = box.session_paths(sid)["workspace"].rstrip("/")
        asked = request.query_params.get("path") or "."
        folder = self._inside(root, asked)
        files = await box.workspace_files(sid)
        items = [{"name": name, "path": posixpath.join(root, folder, name) if folder else f"{root}/{name}",
                  "directory": directory, "bytes": 0, "modified": 0, "symlink": False}
                 for name, directory in self._children(files, folder)]
        return JSONResponse({"root": root, "folder": posixpath.join(root, folder) if folder else root,
                             "items": items, "cut": False})

    async def _file_info(self, request: Request) -> Response:
        path = request.query_params.get("path") or ""
        return JSONResponse({"path": path, "name": posixpath.basename(path), "can_open": False, "can_browse": False,
                             "can_edit": False, "can_preview": False, "reveal_label": "Show in folder"})

    async def _file_preview(self, request: Request) -> Response:
        """The start of a text file of the workspace, read as the agent reads it."""
        box, sid = self._box(), request.path_params["session_id"]
        if box is None:
            return self._absent()
        from ..cli.app import read_inside  # the CLI's own check of what is read

        root = box.session_paths(sid)["workspace"].rstrip("/")
        path = request.query_params.get("path") or ""
        inside = self._inside(root, path)
        info = {"path": path, "name": posixpath.basename(path), "can_open": False, "can_browse": False,
                "can_edit": False, "can_preview": False, "reveal_label": "Show in folder"}
        script = inspect.getsource(read_inside) + (
            "import sys\nsys.stdout.buffer.write(read_inside(sys.argv[1], sys.argv[2], int(sys.argv[3])))\n"
        )
        result = await box.execute_command(shlex.join(["python3", "-c", script, root, inside,
                                                       str(self.PREVIEW_BYTES)]))
        if result.timed_out or result.exit_code != 0:
            return JSONResponse({"error": "This file could not be read.", "file": info}, status_code=404)
        if "\x00" in result.stdout:
            return JSONResponse({"error": "This is a binary file.", "file": info}, status_code=415)
        return JSONResponse({**info, "kind": "text", "size": len(result.stdout), "text": result.stdout})

    # -------- HELPERS -----------------------------------------------------------------
    @staticmethod
    def _children(files: list[str], folder: str) -> list[tuple[str, bool]]:
        """The names right under ``folder`` in a list of file paths, each with
        whether it is a folder; folders first."""
        prefix = f"{folder}/" if folder else ""
        found: dict[str, bool] = {}
        for path in files:
            if not path.startswith(prefix):
                continue
            name, _, rest = path[len(prefix):].partition("/")
            found[name] = found.get(name, False) or bool(rest)
        return sorted(found.items(), key=lambda item: (not item[1], item[0].lower()))

    def _box(self) -> SandboxCore | None:
        """The agent's sandbox bound to this user; None without one."""
        sandbox = self.server.agent.sandbox
        return sandbox.bind(self.server.user_id) if sandbox is not None else None

    @staticmethod
    def _inside(root: str, path: str) -> str:
        """``path`` as a path inside ``root``; one that leaves it is refused."""
        relative = posixpath.relpath(posixpath.normpath(posixpath.join(root, path)), root)
        if relative == ".":
            return ""
        if relative.startswith(".."):
            raise ValueError("That path is outside the workspace.")
        return relative

    async def _talk(self, request: Request, *, changing: bool = False) -> Talk:
        if changing:
            self._same_page(request)
        return await self.server.open(request.path_params["session_id"])

    @staticmethod
    def _same_page(request: Request) -> None:
        """A change comes from this page only: another site's page is refused."""
        origin = request.headers.get("origin")
        if origin is not None and urlsplit(origin).netloc != request.headers.get("host"):
            raise PermissionError("requests from another page are not taken")

    @staticmethod
    async def _body(request: Request) -> Sent:
        try:
            body = await request.json()
        except ValueError:
            return {}
        return t.cast("Sent", body) if isinstance(body, dict) else {}

    @staticmethod
    def _absent() -> Response:
        """Not answered here yet: the page's example answers it."""
        return JSONResponse({"error": "Not here yet.", "code": "not_here"}, status_code=404)

    async def _not_here(self, request: Request) -> Response:
        return self._absent()

    @staticmethod
    async def _forbidden(request: Request, error: Exception) -> Response:
        return JSONResponse({"error": str(error), "code": "forbidden"}, status_code=403)

    @staticmethod
    async def _refused(request: Request, error: Exception) -> Response:
        """A message refused, a call that does not wait, a path outside the workspace."""
        return JSONResponse({"error": str(error), "code": "refused"}, status_code=409)


def serve_web(
    agent: Agent,
    *,
    store: CoreSessionStore | None = None,
    user_id: str = "user",
    port: int = 8765,
) -> None:
    """The web page for ``agent`` on this machine: ``serve_web(agent)``, then
    open http://127.0.0.1:8765."""
    import uvicorn

    # Only this machine: there is no login.
    uvicorn.run(WebPage(AgentServer(agent, store, user_id)).app, host="127.0.0.1", port=port)
