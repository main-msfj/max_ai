"""What is not connected is told as an event, and the turn goes on without it."""

from __future__ import annotations

import asyncio
import socket
from contextlib import asynccontextmanager

import httpx
import pytest
import uvicorn
from a2a.helpers.proto_helpers import new_text_message
from a2a.types.a2a_pb2 import AgentCard, StreamResponse
from mcp.server import MCPServer
from mcp.shared.exceptions import MCPError
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from max_ai.agents import Agent
from max_ai.base import A2ASecret, MCPSecret
from max_ai.capabilities.a2a import A2AAgentConfig, A2AClientManager
from max_ai.capabilities.mcp import HTTPServerConfig, MCPClientManager
from max_ai.core.event_type import ConnectionErrorEvent
from max_ai.errors.client import ClientError
from max_ai.types.connection import ConnectionProblem
from max_ai.types.run_context import RunContext
from tests.middleware.fakes import FakeClient, say

GIVEN, MISSING = "KEY", "NOT_GIVEN_KEY"
SECRETS = {"KEY": "ended-SECRET"}


class Answers:
    """A remote agent already reached that answers everything."""

    async def send_message(self, request, *, context):
        yield StreamResponse(message=new_text_message("ok"))


@asynccontextmanager
async def serving(app):
    """Serve ``app`` on a free port of this machine, and give the port."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    job = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        await job


@pytest.fixture
async def refuses():
    """The port of a server that refuses every key."""
    async def no(_):
        return JSONResponse({"error": "no"}, status_code=401)

    app = Starlette(routes=[Route("/{path:path}", no, methods=["GET", "POST"])])
    async with serving(app) as port:
        yield port


@pytest.fixture
def nobody() -> int:
    """A port where nothing listens."""
    with socket.socket() as one:
        one.bind(("127.0.0.1", 0))
        return one.getsockname()[1]


async def events_of(agent: Agent, ctx: RunContext | None = None) -> tuple[dict, str]:
    ctx = ctx or RunContext(user_id="u", session_id="s1")
    events = [event async for event in agent.run_stream_events("hi", ctx, secrets=SECRETS)]
    told = [event for event in events if isinstance(event, ConnectionErrorEvent)]
    assert "SECRET" not in "".join(event.model_dump_json() for event in told)
    return {(event.kind, event.name): event.problem for event in told}, ctx.messages[-1].text()


async def test_each_one_that_is_not_connected_is_told_with_why_and_the_turn_goes_on(refuses, nobody):
    cases = {"refused": (refuses, GIVEN), "dead": (nobody, GIVEN), "missing": (refuses, MISSING)}
    agent = Agent(
        "a", "d", "i", FakeClient(say("Here."), say("Still.")),
        mcp=[HTTPServerConfig(server_id=name, url=f"http://127.0.0.1:{port}/mcp", secret=MCPSecret(type="bearer", keys=[key]))
             for name, (port, key) in cases.items()],
        a2a=[A2AAgentConfig(agent_id=name, url=f"http://127.0.0.1:{port}", secret=A2ASecret(type="bearer", keys=[key]))
             for name, (port, key) in cases.items()],
    )
    why = {
        "refused": ConnectionProblem.KEY_REFUSED, "dead": ConnectionProblem.NOT_REACHED,
        "missing": ConnectionProblem.MISSING_KEY,
    }
    expected = {(kind, name): problem for kind in ("mcp", "a2a") for name, problem in why.items()}
    assert await events_of(agent) == (expected, "Here.")
    # It is told again in the next turn, also when an MCP server is not tried again yet.
    assert await events_of(agent) == (expected, "Still.")
    await agent.close()


async def test_what_stopped_working_is_told_also_when_the_model_fails(monkeypatch):
    agent = Agent("a", "d", "i", FakeClient())
    events = []

    async def fails(*args):
        agent._mcp.add_server(HTTPServerConfig(server_id="x", url="http://localhost:1"))
        agent._mcp._servers["x"].problem = ConnectionProblem.KEY_REFUSED
        raise RuntimeError("provider down")

    monkeypatch.setattr(agent.client, "complete", fails)
    with pytest.raises(ClientError, match="provider down"):
        async for event in agent.run_stream_events("hi", RunContext(user_id="u", session_id="s1")):
            events.append(event)
    assert [event.name for event in events if isinstance(event, ConnectionErrorEvent)] == ["x"]
    await agent.close()


async def test_a_refused_key_of_a_remote_agent_is_told_until_a_call_works(monkeypatch):
    manager = A2AClientManager()
    secret = A2ASecret(type="bearer", keys=["KEY"])
    manager.add_agent(A2AAgentConfig(agent_id="x", url="http://localhost:1", secret=secret))
    manager.use_secrets({"KEY": "one"})
    remote = manager._remotes["x"]
    remote.client, remote.card = Answers(), AgentCard(name="x")
    for problem, kept in ((ConnectionProblem.KEY_REFUSED, True), (ConnectionProblem.NOT_REACHED, False)):
        remote.problem = problem
        await manager.get_tools()  # reached already: its key is not tried
        assert (manager.problems == {"x": problem}) is kept
    remote.problem = ConnectionProblem.KEY_REFUSED
    await manager.send("x", "hi")
    assert manager.problems == {}
    # Another key: what was told of the old one is forgotten.
    remote.problem = ConnectionProblem.KEY_REFUSED
    manager.use_secrets({"KEY": "one", "OTHER": "x"})
    assert manager.problems == {"x": ConnectionProblem.KEY_REFUSED}
    manager.use_secrets({"KEY": "two"})
    assert manager.problems == {}


async def test_a_key_that_ends_in_the_middle_of_a_turn_is_told_when_it_ends(monkeypatch):
    agent = Agent("a", "d", "i", FakeClient(say("Here."), say("Again.")),
                  a2a=[A2AAgentConfig(agent_id="x", url="http://localhost:1", secret=A2ASecret(type="bearer", keys=[GIVEN]))])
    request = httpx.Request("POST", "http://localhost:1")
    ended = httpx.HTTPStatusError("no", request=request, response=httpx.Response(401, request=request))

    async def none():
        return []

    complete = agent.client.complete

    async def fails(*args):
        agent._a2a.failed("x", ended)
        return await complete(*args)

    monkeypatch.setattr(agent._a2a, "get_tools", none)
    monkeypatch.setattr(agent.client, "complete", fails)
    assert await events_of(agent) == ({("a2a", "x"): ConnectionProblem.KEY_REFUSED}, "Here.")
    await agent.close()


@pytest.mark.parametrize(
    ("status", "told"), [(401, ConnectionProblem.KEY_REFUSED), (403, None), (500, None)]
)
async def test_a_connected_mcp_server_that_refuses_the_key_is_told_and_one_tool_forbidden_is_not(
    status, told
):
    refused: list[int] = []
    server = MCPServer("x")

    @server.tool()
    async def look() -> str:
        return "seen"

    inner = server.streamable_http_app()

    async def app(scope, receive, send):
        if scope["type"] == "http" and refused:
            await JSONResponse({"error": "no"}, status_code=refused[0])(scope, receive, send)
        else:
            await inner(scope, receive, send)

    async with serving(app) as port:
        manager = MCPClientManager()
        manager.add_server(
            HTTPServerConfig(server_id="x", url=f"http://127.0.0.1:{port}/mcp")
        )
        await manager.connect("x")
        refused.append(status)
        with pytest.raises(MCPError):
            await manager.call_tool("x", "look", {})
        assert manager.problems.get("x") is told
        # The connection was not cut: it works as soon as the server accepts again.
        refused.clear()
        await manager.call_tool("x", "look", {})
        assert manager.problems == {}
        await manager.disconnect_all()


async def test_a_call_that_began_before_the_refusal_does_not_hide_it():
    manager = MCPClientManager()
    manager.add_server(HTTPServerConfig(server_id="x", url="http://localhost:1"))
    server = manager._servers["x"]
    server.worker = asyncio.create_task(asyncio.sleep(60))

    async def call(refused: bool) -> None:
        running = asyncio.create_task(manager._request("x", "list_tools"))
        _, _, future = await server.requests.get()
        if refused:
            manager._answered(server, 401)  # another call, meanwhile
        future.set_result("ok")
        await running

    await call(refused=True)
    assert manager.problems == {"x": ConnectionProblem.KEY_REFUSED}
    await call(refused=False)  # one that began after it and works
    assert manager.problems == {}
    server.worker.cancel()


async def test_a_key_refused_over_sse_is_told_too():
    refused: list[int] = []
    inner = MCPServer("x").sse_app()

    async def app(scope, receive, send):
        if scope["type"] == "http" and refused:
            await JSONResponse({"error": "no"}, status_code=refused[0])(scope, receive, send)
        else:
            await inner(scope, receive, send)

    async with serving(app) as port:
        manager = MCPClientManager()
        manager.add_server(HTTPServerConfig(
            server_id="x", url=f"http://127.0.0.1:{port}/sse", transport_protocol="sse"
        ))
        await manager.connect("x")
        refused.append(401)
        # The SDK only logs it, so the call itself gets no answer.
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(manager.call_tool("x", "look", {}), 1)
        assert manager.problems == {"x": ConnectionProblem.KEY_REFUSED}
        await manager.disconnect_all()


async def test_an_agent_with_everything_connected_tells_nothing():
    agent = Agent("a", "d", "i", FakeClient(say("Here.")))
    assert await events_of(agent) == ({}, "Here.")
    await agent.close()


class Seen(FakeClient):
    """Keeps the messages each call was sent, as text."""

    def __init__(self, *replies) -> None:
        super().__init__(*replies)
        self.sent: list[str] = []

    async def complete(self, messages, tools, output_format):  # type: ignore[override]
        self.sent.append(str(messages))
        return await super().complete(messages, tools, output_format)


async def test_the_model_is_told_in_each_turn_what_it_cannot_use(refuses, nobody):
    client, ctx = Seen(*[say("Here.")] * 3), RunContext(user_id="u", session_id="s")
    agent = Agent(
        "a", "d", "i", client,
        mcp=[HTTPServerConfig(server_id="files", url=f"http://127.0.0.1:{refuses}/mcp", secret=MCPSecret(type="bearer", keys=[GIVEN]))],
        a2a=[A2AAgentConfig(agent_id="stock", url=f"http://127.0.0.1:{nobody}")],
    )
    # 1. Both in one note, before the first answer and without the key.
    await agent.run("hi", ctx, secrets=SECRETS)
    assert client.sent[0].count("In this turn you cannot use") == 1
    assert "- agent stock: it does not answer" in client.sent[0]
    assert "- MCP server files: its key was refused" in client.sent[0] and "SECRET" not in client.sent[0]
    # 2. The agent is back: the note of the next turn no longer names it.
    remote = agent._a2a._remotes["stock"]
    remote.client, remote.card = Answers(), AgentCard(name="stock", description="knows")
    await agent.run("hi", ctx, secrets=SECRETS)
    assert client.sent[1].count("In this turn you cannot use") == 2
    assert client.sent[1].count("- agent stock:") == 1 and client.sent[1].count("- MCP server files:") == 2


async def test_a_key_that_ended_is_told_when_only_the_look_at_a_task_finds_it(monkeypatch):
    client, ctx = Seen(say("Here.")), RunContext(user_id="u", session_id="s")
    agent = Agent("a", "d", "i", client, a2a=[A2AAgentConfig(agent_id="stock", url="http://localhost:1")])
    remote = agent._a2a._remotes["stock"]
    remote.client, remote.card = Answers(), AgentCard(name="stock")  # reached in an older turn
    ctx.a2a_tasks["stock/t1"] = {"task_id": "t1", "agent_id": "stock", "tool_name": "agent_stock"}
    request = httpx.Request("POST", "http://localhost:1")
    ended = httpx.HTTPStatusError("no", request=request, response=httpx.Response(401, request=request))

    async def refused(self, request, *, context):
        raise ended

    monkeypatch.setattr(Answers, "get_task", refused, raising=False)
    await agent.run("hi", ctx)
    assert "- agent stock: its key was refused" in client.sent[0]
    assert "stock/t1" in ctx.a2a_tasks  # it is looked at again later


async def test_with_everything_connected_nothing_is_said():
    client = Seen(say("Here."))
    await Agent("a", "d", "i", client).run("hi", RunContext(user_id="u", session_id="s"))
    assert "you cannot use" not in client.sent[0]
