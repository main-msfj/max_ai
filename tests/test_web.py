"""The web page over the server: what it is told, the history it draws,
and the routes it asks, each in the page's own shapes."""

from __future__ import annotations

import typing as t

import httpx

from max_ai.agents import Agent
from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.core.event_type import (
    ConnectionErrorEvent,
    ModelCallEvent,
    ModelResponseEvent,
    ModelStreamChunkEvent,
    ToolApprovalEvent,
    ToolCallEvent,
    ToolCallResponseEvent,
)
from max_ai.core.messages import AssistantMessage, ToolCall, ToolMessage, UserMessage
from max_ai.interface.server import AgentServer, WebPage
from max_ai.interface.server.web import PageEvents, WebShapes
from max_ai.types.connection import ConnectionProblem
from max_ai.types.tool_call import ToolResult
from tests.middleware.fakes import FakeClient, say


def page_of(tmp_path) -> httpx.AsyncClient:
    agent = Agent("a", "d", "i", FakeClient(say("hello")))
    served = AgentServer(agent, SQLiteSessionStore(tmp_path / "s.db"))
    transport = httpx.ASGITransport(app=WebPage(served).app)
    return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1")


def test_the_text_comes_in_pieces_and_a_whole_answer_only_when_it_did_not():
    page = PageEvents()
    assert page.turn(ModelCallEvent(source="m", model="x", input_messages=[]), {}) == [{"type": "model_call"}]
    assert page.turn(ModelStreamChunkEvent(source="m", chunk="hi"), {}) == [{"type": "text", "delta": "hi"}]
    # 1. Already streamed: the whole answer is not drawn twice.
    assert page.turn(ModelResponseEvent(source="m", response="hi"), {}) == [{"type": "block_end"}]
    # 2. Not streamed: it is drawn whole.
    page.turn(ModelCallEvent(source="m", model="x", input_messages=[]), {})
    assert page.turn(ModelResponseEvent(source="m", response="yo"), {})[0] == {"type": "assistant", "text": "yo"}


def test_one_tool_line_runs_at_a_time_and_one_that_waits_is_said_so():
    page = PageEvents()
    first = ToolCallEvent(source="t", tool_name="bash", parameters={"command": "ls"}, tool_call_id="c1")
    second = ToolCallEvent(source="t", tool_name="bash", parameters={"command": "pwd"}, tool_call_id="c2")
    assert page.turn(first, {})[0]["type"] == "tool_start"
    assert page.turn(second, {}) == []
    # 1. The open line ends; the one started meanwhile is drawn whole when it ends.
    done = ToolCallResponseEvent(source="t", tool_call_id="c1", tool_result=ToolResult.success_result("c1", "a"))
    assert page.turn(done, {}) == [{"type": "tool_end", "ok": True, "status": "", "output": "a"}]
    late = ToolCallResponseEvent(source="t", tool_call_id="c2", tool_result=ToolResult.success_result("c2", "/"))
    assert page.turn(late, {})[0] | {"args": None} == {"type": "tool", "name": "bash", "args": None, "ok": True,
                                                         "status": "", "output": "/"}
    # 2. A call that waits for approval closes its line without counting as failed.
    page.turn(ToolCallEvent(source="t", tool_name="bash", parameters={}, tool_call_id="c3"), {})
    paused = page.turn(ToolApprovalEvent(source="t", tool_name="bash", parameters={}, tool_call_id="c3"), {})
    assert paused[0]["ok"] is True and paused[0]["status"] == "waits for your approval"


def test_calls_that_wait_become_cards_and_every_end_is_followed_by_idle():
    page = PageEvents()
    calls = [{"call_id": "c1", "tool_name": "bash", "parameters": {}, "needs": "approval"}]
    waiting = page.turn({"event_type": "waiting", "calls": calls}, {"busy": False})
    assert [sent["type"] for sent in waiting] == ["waiting", "turn_end", "idle"]
    assert waiting[0]["calls"] == calls and waiting[1]["status"] == "waiting"
    failed = page.turn({"event_type": "failed", "error": "boom"}, {})
    assert failed[0] == {"type": "turn_end", "status": "error", "summary": "boom", "state": {}}


def test_what_is_not_connected_is_a_note_with_what_to_do():
    said: dict[tuple[t.Literal["mcp", "a2a", "skill"], str, ConnectionProblem], str] = {
        ("mcp", "files", ConnectionProblem.KEY_REFUSED):
            "MCP server files is not connected: its key was refused. Connect it again.",
        ("a2a", "stock", ConnectionProblem.NOT_REACHED):
            "Agent stock is not connected: it does not answer. It is tried again later.",
        ("a2a", "stock", ConnectionProblem.MISSING_KEY):
            "Agent stock is not connected: its key was not given. Connect it to use it.",
        ("skill", "MAPS_KEY", ConnectionProblem.MISSING_KEY):
            "The skills miss the key MAPS_KEY: connect it to use them whole.",
    }
    for (kind, name, problem), text in said.items():
        event = ConnectionErrorEvent(source="a", kind=kind, name=name, problem=problem)
        assert PageEvents().turn(event, {}) == [{"type": "note", "text": text}]


def test_the_history_closes_each_turn_and_puts_each_result_on_its_line():
    call = ToolCall(id="c1", tool_name="bash", parameters={"command": "ls"})
    messages = [
        UserMessage(source="user", content="hi"),
        AssistantMessage(source="llm", content="", tool_calls=[call]),
        ToolMessage(source="t", content="a.txt", tool_call_id="c1", tool_name="bash", success=True),
        AssistantMessage(source="llm", content="done"),
        UserMessage(source="harness", content="[harness] not shown"),
        UserMessage(source="user", content="again"),
    ]
    shown = WebShapes.history(messages, busy=True)
    assert [s["type"] for s in shown] == ["user", "tool", "assistant", "turn_end", "user"]
    assert shown[1]["ok"] is True and shown[1]["output"] == "a.txt"
    assert shown[-1]["n"] == 1
    assert WebShapes.title(messages) == "hi"


async def test_the_routes_it_has_answer_and_the_others_are_left_to_the_example(tmp_path):
    async with page_of(tmp_path) as http:
        assert (await http.get("/api/ping")).json()["max_ai"] is True
        state = (await http.get("/api/state")).json()
        assert state["sessions"] == [] and state["no_project"]["sessions"] == []
        # 1. What is not here yet: 404 not_here, which the page's example answers.
        missing = await http.get("/api/workbench/git")
        assert missing.status_code == 404 and missing.json()["code"] == "not_here"
        # 2. A change from another site's page is refused.
        refused = await http.post("/api/sessions", headers={"origin": "http://evil.example"})
        assert refused.status_code == 403
        made = (await http.post("/api/sessions")).json()
        assert (await http.get(f"/api/sessions/{made['id']}")).json()["history"] == []


async def test_an_empty_message_is_refused_with_its_reason(tmp_path):
    async with page_of(tmp_path) as http:
        made = (await http.post("/api/sessions")).json()
        refused = await http.post(f"/api/sessions/{made['id']}/message", json={"text": " "})
        assert refused.status_code == 409 and refused.json()["error"] == "text is needed"
