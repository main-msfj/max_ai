"""The keys and the developer's own objects come with each run and are never stored."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest
import uvicorn
from mcp.server import MCPServer
from starlette.responses import JSONResponse

from max_ai.agents import Agent
from max_ai.base import MCPSecret, SkillSecret
from max_ai.base.tools import ToolContext
from max_ai.capabilities.mcp import HTTPServerConfig
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.capabilities.skills.local import LocalSkills
from max_ai.capabilities.tools.bash import BashTool
from max_ai.capabilities.tools.function_as_tool import FunctionAsTool
from max_ai.core.event_type import ConnectionErrorEvent
from max_ai.core.messages import AssistantMessage, ToolCall
from max_ai.interface.server import AgentServer
from max_ai.types.connection import ConnectionProblem
from max_ai.types.run_context import RunContext
from max_ai.types.tools import ToolApprovalMode
from tests.middleware.fakes import FakeClient, say


@asynccontextmanager
async def docs(valid: set[str], seen: list[str]):
    """An MCP server of this machine that accepts only the keys in ``valid``; its port."""
    server = MCPServer("docs")

    @server.tool()
    async def look() -> str:
        return "seen"

    inner = server.streamable_http_app()

    async def app(scope, receive, send):
        key = dict(scope.get("headers") or []).get(b"authorization", b"").decode()
        if scope["type"] == "http":
            seen.append(key)
            if key.removeprefix("Bearer ") not in valid:
                return await JSONResponse({"error": "no"}, status_code=401)(scope, receive, send)
        await inner(scope, receive, send)

    served = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    job = asyncio.create_task(served.serve())
    while not served.started:
        await asyncio.sleep(0.01)
    try:
        yield served.servers[0].sockets[0].getsockname()[1]
    finally:
        served.should_exit = True
        await job


async def problems(agent: Agent, ctx: RunContext, **given) -> dict[str, ConnectionProblem]:
    events = [event async for event in agent.run_stream_events("hi", ctx, **given)]
    return {event.name: event.problem for event in events if isinstance(event, ConnectionErrorEvent)}


async def test_a_new_key_connects_at_once_and_one_taken_away_disconnects(monkeypatch):
    monkeypatch.setenv("DOCS", "good-1")  # the environment is never looked at
    valid, seen, ctx = {"good-1"}, list[str](), RunContext(user_id="u", session_id="s1")
    async with docs(valid, seen) as port:
        agent = Agent("a", "d", "i", FakeClient(*[say("ok")] * 6), mcp=[HTTPServerConfig(
            server_id="docs", url=f"http://127.0.0.1:{port}/mcp", secret=MCPSecret(type="bearer", keys=["DOCS"]),
        )])
        assert await problems(agent, ctx) == {"docs": ConnectionProblem.MISSING_KEY} and seen == []
        # 1. It comes: connected now, without waiting the minute of a failed server.
        assert await problems(agent, ctx, secrets={"DOCS": "good-1"}) == {}
        # 2. Nothing given: the last ones stay, and the connection too.
        worker = agent._mcp._servers["docs"].worker
        assert await problems(agent, ctx) == {} and agent._mcp._servers["docs"].worker is worker
        # 3. It changed: another connection, with the new one.
        valid.clear()
        valid.add("good-2")
        seen.clear()
        assert await problems(agent, ctx, secrets={"DOCS": "good-2"}) == {}
        assert "Bearer good-2" in seen and agent._mcp._servers["docs"].worker is not worker
        # 4. A wrong one, and none at all.
        assert await problems(agent, ctx, secrets={"DOCS": "bad"}) == {"docs": ConnectionProblem.KEY_REFUSED}
        assert await problems(agent, ctx, secrets={"DOCS": None}) == {"docs": ConnectionProblem.MISSING_KEY}
        await agent.close()
    # Nothing of them is in what is saved.
    assert "good-" not in ctx.model_dump_json() + agent.serialize().model_dump_json()


async def test_the_skills_see_their_keys_and_a_missing_one_is_told(tmp_path):
    folder = tmp_path / "source" / "pdf"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("---\nname: pdf\ndescription: Work with pdf\n---\n")
    (tmp_path / "box").mkdir()
    agent = Agent(
        "a", "d", "i", FakeClient(*[say("ok")] * 3), sandbox=LocalSandbox(root=str(tmp_path / "box")),
        skills=LocalSkills(str(tmp_path / "source"), ["pdf"], secret=SkillSecret(keys=["PDF_KEY"])),
        toolset=[BashTool()],
    )
    ctx = RunContext(user_id="u", session_id="s1")

    async def shown() -> str:
        box = await agent._sandbox(ctx)
        return (await box.execute_command("echo -n $PDF_KEY")).stdout

    assert await problems(agent, ctx) == {"PDF_KEY": ConnectionProblem.MISSING_KEY} and await shown() == ""
    assert await problems(agent, ctx, secrets={"PDF_KEY": "one"}) == {} and await shown() == "one"
    # A new one is seen by the sandbox that was open already.
    assert await problems(agent, ctx, secrets={"PDF_KEY": "two"}) == {} and await shown() == "two"
    # And by a turn that is already at work: nothing opens the sandbox again.
    await agent.use_secrets({"PDF_KEY": "three"})
    assert (await agent._boxes["u"].execute_command("echo -n $PDF_KEY")).stdout == "three"
    await agent.close()


async def test_a_change_of_keys_cut_half_way_is_finished_the_next_time(monkeypatch):
    seen: dict[str, list[str]] = {"one": [], "two": []}
    async with docs({"old", "new"}, seen["one"]) as first, docs({"old", "new"}, seen["two"]) as second:
        agent = Agent("a", "d", "i", FakeClient(say("ok"), say("ok")), mcp=[
            HTTPServerConfig(server_id=name, url=f"http://127.0.0.1:{port}/mcp",
                             secret=MCPSecret(type="bearer", keys=["K"]))
            for name, port in (("one", first), ("two", second))
        ])
        ctx = RunContext(user_id="u", session_id="s1")
        assert await problems(agent, ctx, secrets={"K": "old"}) == {}
        # The turn is stopped while the first server is being closed.
        real = agent._mcp.disconnect

        async def stopped(server_id: str) -> None:
            raise asyncio.CancelledError

        monkeypatch.setattr(agent._mcp, "disconnect", stopped)
        with pytest.raises(asyncio.CancelledError):
            await agent.use_secrets({"K": "new"})
        monkeypatch.setattr(agent._mcp, "disconnect", real)
        seen["one"].clear()
        seen["two"].clear()
        # The same keys again: both servers end with the new one.
        assert await problems(agent, ctx, secrets={"K": "new"}) == {}
        assert "Bearer new" in seen["one"] and "Bearer new" in seen["two"]
        await agent.close()


@pytest.mark.parametrize("given", [{"db": "my-db"}, None])
async def test_the_tools_get_the_deps_of_their_turn_and_no_other(given):
    got: list[object] = []

    def save(tool_ctx: ToolContext) -> str:
        """Save it."""
        got.append(tool_ctx.deps.get("db"))
        return "saved"

    call = AssistantMessage(source="llm", content="", tool_calls=[ToolCall(id="c", tool_name="save", parameters={})])
    agent = Agent("a", "d", "i", FakeClient(call, say("ok"), call, say("ok")), toolset=[
        FunctionAsTool(save, approval_mode=ToolApprovalMode.AUTO_APPROVED)
    ])
    ctx = RunContext(user_id="u", session_id="s1")
    await agent.run("hi", ctx, deps={"db": "first"})
    await agent.run("hi", ctx, deps=given)
    assert got == ["first", (given or {}).get("db")]
    assert "my-db" not in ctx.model_dump_json() and "first" not in ctx.model_dump_json()
    await agent.close()


async def test_the_server_gives_its_keys_before_it_looks_at_a_conversation_and_its_deps_in_every_turn(tmp_path):
    got: list[object] = []

    def save(tool_ctx: ToolContext) -> str:
        """Save it."""
        got.append(tool_ctx.deps.get("db"))
        return "saved"

    call = AssistantMessage(source="llm", content="", tool_calls=[ToolCall(id="c", tool_name="save", parameters={})])
    agent = Agent("a", "d", "i", FakeClient(call, say("ok")), toolset=[
        FunctionAsTool(save, approval_mode=ToolApprovalMode.AUTO_APPROVED)
    ])
    server = AgentServer(
        agent, SQLiteSessionStore(tmp_path / "s.db"), deps={"db": "my-db"}, secrets={"DOCS": "one", "NONE": None}
    )
    talk = await server.open("s1")
    assert agent._secrets == {"DOCS": "one"}
    server.send(talk, "hi")
    await talk.job
    assert got == ["my-db"]
    # A conversation already open is reached, to stop it, while a server is being connected.
    async with agent._mcp_lock:
        assert await asyncio.wait_for(server.open("s1"), 1) is talk
    await server.close()
