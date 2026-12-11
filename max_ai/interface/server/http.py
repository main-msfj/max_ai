"""An ``AgentServer`` over HTTP, to try an agent: send a message, watch what
happens, approve, answer, stop, and read the spans of each turn.

For testing only: one agent, one user, on this machine. It has no login and
changes no permissions or settings; those are the host's (the CLI, or yours).
"""

from __future__ import annotations

import json
import typing as t
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from ...background import BackgroundType
from ...core.event_type import CoreEvent
from .talk import Sent, Talk

if t.TYPE_CHECKING:
    from .server import AgentServer


class Routes:
    """Each route is a thin cover over one method of the server."""

    def __init__(self, server: AgentServer) -> None:
        self.server = server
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

    @asynccontextmanager
    async def _life(self, app: Starlette) -> AsyncIterator[None]:
        self.server.start()
        try:
            yield
        finally:
            await self.server.close()

    # -------- THE ROUTES ----------------------------------------------------------------
    async def _sessions(self, request: Request) -> Response:
        self._no_page(request)
        return JSONResponse({"sessions": [info.model_dump(mode="json") for info in await self.server.sessions()]})

    async def _history(self, request: Request) -> Response:
        """The conversation as it is kept: its messages, todos, summary and the rest."""
        talk = await self._talk(request)
        return JSONResponse(talk.ctx.model_dump(mode="json"))

    async def _delete(self, request: Request) -> Response:
        return JSONResponse({"deleted": await self.server.delete(await self._talk(request))})

    async def _message(self, request: Request) -> Response:
        talk, body = await self._talk(request), await self._body(request)
        text = body.get("text")
        self.server.send(talk, text if isinstance(text, str) else "")
        return JSONResponse({"session_id": talk.ctx.session_id}, status_code=202)

    async def _events(self, request: Request) -> Response:
        talk = await self._talk(request)

        async def told() -> AsyncIterator[dict[str, str]]:
            async for said in self.server.listen(talk):
                sent = said.model_dump(mode="json") if isinstance(said, CoreEvent) else said
                yield {"event": sent["event_type"], "data": json.dumps(sent)}

        return EventSourceResponse(told())

    async def _approve(self, request: Request) -> Response:
        talk, body = await self._talk(request), await self._body(request)
        # This once only: no rule is kept over HTTP.
        await self.server.approve(talk, str(body.get("call_id")), body.get("approve") is True)
        return JSONResponse({"waiting": self.server.waiting(talk.ctx)}, status_code=202)

    async def _answer(self, request: Request) -> Response:
        talk, body = await self._talk(request), await self._body(request)
        given, comment = body.get("answers"), body.get("comment")
        self.server.answer(
            talk, str(body.get("call_id")),
            t.cast("dict[str, str | list[str]]", given) if isinstance(given, dict) else None,
            accept=body.get("accept") is True, comment=comment if isinstance(comment, str) else None,
        )
        return JSONResponse({"waiting": self.server.waiting(talk.ctx)}, status_code=202)

    async def _stop(self, request: Request) -> Response:
        await self.server.stop(await self._talk(request))
        return JSONResponse({"stopped": True})

    async def _spans(self, request: Request) -> Response:
        return JSONResponse({"turns": await self.server.spans(await self._talk(request))})

    async def _tasks(self, request: Request) -> Response:
        found = await self.server.tasks(await self._talk(request))
        return JSONResponse({"tasks": [
            {"type": task.type.value, "id": task.id, "state": task.state.value, "name": task.name}
            for task in found
        ]})

    async def _stop_task(self, request: Request) -> Response:
        talk, body = await self._talk(request), await self._body(request)
        await self.server.stop_task(talk, BackgroundType(body.get("type")), str(body.get("id")))
        return JSONResponse({"stopped": True})

    async def _background(self, request: Request) -> Response:
        self.server.to_background(await self._talk(request))
        return JSONResponse({"sent": True})

    # -------- HELPERS -----------------------------------------------------------------
    async def _talk(self, request: Request) -> Talk:
        self._no_page(request)
        return await self.server.open(request.path_params["session_id"])

    @staticmethod
    def _no_page(request: Request) -> None:
        """A browser says which page asks. No page is served here, so none is answered."""
        if "origin" in request.headers:
            raise ValueError("requests from a web page are not taken")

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
