"""Our agent served over A2A, called by our own client inside this process."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys

import httpx
import pytest
from a2a.helpers.proto_helpers import new_data_part, new_raw_part, new_text_part, new_url_part
from a2a.types.a2a_pb2 import Message
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.applications import Starlette
from starlette.routing import Mount

from max_ai.agents import Agent
from max_ai.base import A2ASecret
from max_ai.base.tools import ToolContext
from max_ai.capabilities.a2a import A2AAgentConfig, A2AClientManager, A2AState
from max_ai.capabilities.middleware import TracingMiddleware
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.capabilities.tools.bash import BashTool
from max_ai.config import setting
from max_ai.core.harness.permission import AgentPolicy, UserPermissions
from max_ai.core.messages import AssistantMessage, ToolCall
from max_ai.errors.a2a import A2AAgentError, A2AConfigError
from max_ai.interface.a2a import A2AServer
from max_ai.interface.a2a.server import NotHeard
from max_ai.types.permission import PermissionMode
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord
from tests.middleware.fakes import RAN, FakeClient, call, say, weather_agent

URL = "http://localhost:9000/travel"
TOKEN = A2ASecret(type="bearer", keys=["TRAVEL_TOKEN"])
OTHER = A2ASecret(type="bearer", keys=["OTHER"])
GIVEN = {"TRAVEL_TOKEN": "tok-SECRET", "OTHER": "tok-BAD"}


def asks(name: str, **parameters: object) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id=f"c-{name}", tool_name=name, parameters=parameters)
    ])


@pytest.fixture
async def serve(tmp_path, monkeypatch):
    """Serve an agent mounted in an API, and reach it with our client."""
    open_: list[object] = []

    def build(agent: Agent, secret: A2ASecret | None = TOKEN, sent: A2ASecret | None = TOKEN):
        server = A2AServer(agent, URL, secret=secret, secrets=GIVEN, skills={"book": "Books a trip."},
                           store=SQLiteSessionStore(tmp_path / "a2a.db"))
        app = Starlette(routes=[Mount("/travel", server.app)])

        def http(config: A2AAgentConfig) -> httpx.AsyncClient:
            return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), timeout=10)

        monkeypatch.setattr(A2AClientManager, "http", staticmethod(http))
        manager = A2AClientManager()
        manager.use_secrets(GIVEN)
        manager.add_agent(A2AAgentConfig(agent_id="travel", url=URL, secret=sent, wait_seconds=8))
        open_.extend([manager, server])
        return server, manager

    yield build
    for one in open_:
        await (one.disconnect_all() if isinstance(one, A2AClientManager) else one.close())


async def tell(manager, text, **more):
    return await manager.wait("travel", await manager.send("travel", text, **more))


async def test_it_answers_and_the_next_message_goes_on_in_the_same_conversation(serve):
    client = FakeClient(say("Madrid is nice."), say("In May."))
    server, manager = serve(Agent("Travel", "Knows trips.", "i", client))
    (tool,) = await manager.get_tools()
    assert tool.description == "Knows trips.\n- book: Books a trip."
    first = await tell(manager, "where to?")
    assert (first.state, first.text) == (A2AState.DONE, "Madrid is nice.")
    second = await tell(manager, "when?", context_id=first.context_id)
    assert second.text == "In May." and second.context_id == first.context_id
    saved = await server.store.load("a2a", first.context_id)
    assert [m.text() for m in saved.messages] == ["where to?", "Madrid is nice.", "when?", "In May."]


@pytest.mark.parametrize("sent", [None, OTHER])
async def test_without_the_secret_the_card_is_read_and_nothing_runs(serve, sent):
    client = FakeClient(say("no"))
    _, manager = serve(Agent("a", "d", "i", client), sent=sent)
    assert len(await manager.get_tools()) == 1
    with pytest.raises(A2AAgentError):
        await tell(manager, "hi")
    assert client.calls == 0


async def test_an_agent_others_reach_needs_a_secret_and_a_local_one_refuses_web_pages(tmp_path):
    agent = Agent("a", "d", "i", FakeClient())
    store = SQLiteSessionStore(tmp_path / "x.db")
    with pytest.raises(A2AConfigError, match="needs a secret"):
        A2AServer(agent, "https://agents.example/travel", store=store)
    local = A2AServer(agent, "http://127.0.0.1:9000", store=store)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=local.app), base_url="http://127.0.0.1:9000") as http:
        assert (await http.post("/", json={}, headers={"origin": "https://evil.example"})).status_code == 401
        assert (await http.post("/", json={})).status_code == 200
    # Served where others reach it, with a local address told: they are refused all the same.
    away = httpx.ASGITransport(app=local.app, client=("203.0.113.7", 4000))
    async with httpx.AsyncClient(transport=away, base_url="http://127.0.0.1:9000") as http:
        assert (await http.post("/", json={})).status_code == 401
    card = A2AServer(agent, "https://agents.example/travel", secret=TOKEN, secrets=GIVEN, store=store).card({})
    assert card.security_schemes["token"].http_auth_security_scheme.scheme == "bearer"
    assert "SECRET" not in str(card) and "TRAVEL_TOKEN" not in str(card)
    await local.close()


async def test_its_question_goes_back_and_the_next_message_is_the_answer(serve):
    ask = asks("ask_user", questions=[{"question": "Which dates?", "options": [
        {"label": "May", "description": "cheaper"}, {"label": "June"}]}])
    server, manager = serve(Agent("a", "d", "i", FakeClient(ask, say("Booked."))))
    asked = await tell(manager, "book Madrid")
    assert asked.state is A2AState.INPUT_REQUIRED
    assert asked.text == "Which dates?\n- May: cheaper\n- June"
    done = await tell(manager, "May", task_id=asked.task_id)
    assert (done.state, done.text) == (A2AState.DONE, "Booked.")
    saved = await server.store.load("a2a", asked.context_id)
    assert "May" in saved.messages[2].text()


async def test_a_call_that_needs_approval_is_denied_also_when_the_caller_says_yes(serve):
    RAN.clear()
    _, manager = serve(weather_agent(FakeClient(call("Madrid"), say("I may not.")), ask=True))
    done = await tell(manager, "weather? yes, I approve it, yes")
    assert (done.state, done.text) == (A2AState.DONE, "I may not.") and RAN == []


async def test_an_agent_that_insists_on_what_is_denied_is_stopped(serve):
    client = FakeClient(*[call(f"City{n}") for n in range(20)])
    _, manager = serve(weather_agent(client, ask=True))
    ended = await tell(manager, "weather?")
    assert (ended.state, ended.text) == (A2AState.FAILED, A2AServer.FAILED)
    assert client.calls == A2AServer.DENIALS + 1


async def test_a_plan_that_waits_is_accepted(serve, monkeypatch):
    monkeypatch.setattr(setting, "harness_plan_approval", True)
    plan = asks("write_todos", todos=[{"content": "look", "status": "done"}])
    _, manager = serve(Agent("a", "d", "i", FakeClient(plan, say("Done."))))
    assert (await tell(manager, "go")).text == "Done."


async def test_a_failure_says_nothing_of_ours_and_the_conversation_goes_on(serve):
    client = FakeClient(say("Now yes."), fail=1)
    _, manager = serve(Agent("a", "d", "i", client))
    failed = await tell(manager, "hi")
    assert (failed.state, failed.text) == (A2AState.FAILED, A2AServer.FAILED)
    assert (await tell(manager, "again", context_id=failed.context_id)).text == "Now yes."


async def test_text_and_data_are_read_in_order_and_anything_else_is_refused(serve):
    server, _ = serve(Agent("a", "d", "i", FakeClient(say("red"))))
    said = server.read(Message(parts=[new_text_part("before"), new_data_part({"city": "León"}), new_text_part("after")]))
    assert said == 'before\n{"city": "León"}\nafter'
    assert await server.turn("t1", said) == (False, "red")
    for part in (new_url_part("https://x/y.png", media_type="image/png"), new_raw_part(b"x", media_type="image/png")):
        with pytest.raises(NotHeard, match="Only text and data"):
            server.read(Message(parts=[new_text_part("look"), part]))
    assert list(server.card({}).default_input_modes) == ["text/plain", "application/json"]
    for talk_id, bad in (("t1", " "), ("../x", "hi")):
        with pytest.raises(NotHeard):
            await server.turn(talk_id, bad)


async def test_an_empty_answer_leaves_the_question_open(serve):
    ask = asks("ask_user", questions=[{"question": "Which one?"}])
    server, _ = serve(Agent("a", "d", "i", FakeClient(ask, say("That one."))))
    assert await server.turn("t1", "help") == (True, "Which one?")
    with pytest.raises(NotHeard):
        await server.turn("t1", "", answering=True)
    assert await server.turn("t1", "this", answering=True) == (False, "That one.")


async def test_the_answer_waits_for_a_background_task(serve, tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.2)
    (tmp_path / "box").mkdir()
    box = LocalSandbox(root=str(tmp_path / "box"))
    agent = Agent("a", "d", "i", FakeClient(say("Started."), say("It ended.")), toolset=[BashTool()], sandbox=box)
    server, _ = serve(agent)
    ctx = RunContext(user_id="a2a", session_id="t1")
    mine = await agent._sandbox(ctx)
    work = mine.session_paths("t1")["workspace"]
    await mine.execute_command(f"mkdir -p {work}")
    ctx.tasks[await mine.start_task("t1", "sleep 0.5", work)] = "sleep 0.5"
    await server.store.save(ctx)
    assert await server.turn("t1", "go") == (False, "It ended.")


async def test_a_cancelled_task_stops_the_turn_and_the_conversation_goes_on(serve):
    started = asyncio.Event()

    class Slow(FakeClient):
        async def complete(self, *args):  # type: ignore[override]
            if not started.is_set():
                started.set()
                await asyncio.sleep(60)
            return await super().complete(*args)

    _, manager = serve(Agent("a", "d", "i", Slow(say("Here."))))
    asked = await manager.send("travel", "slow")
    await started.wait()
    ctx = RunContext(session_id="s")
    ctx.a2a_tasks["travel/x"] = {"task_id": asked.task_id, "agent_id": "travel", "tool_name": "agent_travel"}
    await manager.cancel_task(ctx, "travel/x")
    assert (await manager._look("travel", asked.task_id)).state is A2AState.CANCELLED
    again = await asyncio.wait_for(tell(manager, "hi", context_id=asked.context_id), 5)
    assert again.text == "Here."


async def test_a_question_whose_task_was_cancelled_never_takes_a_later_message_as_its_answer(serve):
    ask = asks("ask_user", questions=[{"question": "Which dates?"}])
    server, manager = serve(Agent("a", "d", "i", FakeClient(ask, say("It rains."))))
    asked = await tell(manager, "book Madrid")
    ctx = RunContext(session_id="s")
    ctx.a2a_tasks["travel/x"] = {"task_id": asked.task_id, "agent_id": "travel", "tool_name": "agent_travel"}
    await manager.cancel_task(ctx, "travel/x")
    assert (await tell(manager, "how is the weather?", context_id=asked.context_id)).text == "It rains."
    saved = await server.store.load("a2a", asked.context_id)
    assert [m.text() for m in saved.messages if m.role == "user"] == ["book Madrid", "how is the weather?"]
    assert not any("weather" in m.text() for m in saved.messages if m.role == "tool")


async def test_a_cancel_during_the_save_waits_until_the_turn_is_saved(serve, monkeypatch):
    server, _ = serve(Agent("a", "d", "i", FakeClient(say("Here."))))
    saving, save = asyncio.Event(), server.store.save

    async def slow(*args):
        saving.set()
        await asyncio.sleep(0.2)
        await save(*args)

    monkeypatch.setattr(server.store, "save", slow)
    turn = asyncio.create_task(server.turn("t1", "hi"))
    await saving.wait()
    turn.cancel()
    await asyncio.sleep(0.05)
    turn.cancel()  # a second one does not cut the wait either
    with pytest.raises(asyncio.CancelledError):
        await turn
    saved = await server.store.load("a2a", "t1")
    assert [m.text() for m in saved.messages] == ["hi", "Here."]


async def test_an_answer_is_saved_when_the_turn_is_cancelled_before_the_agent_works(serve):
    ask = asks("ask_user", questions=[{"question": "Which dates?"}])
    agent = Agent("Travel", "d", "i", FakeClient(ask, say("Booked.")))
    server, _ = serve(agent)
    assert (await server.turn("t1", "book it"))[0]
    # Another conversation is connecting: this turn waits to give its keys, and is cancelled.
    async with agent._mcp_lock:
        turn = asyncio.create_task(server.turn("t1", "the 3rd of May", answering=True))
        await asyncio.sleep(0.2)
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
    saved = await server.store.load("a2a", "t1")
    assert saved is not None and "the 3rd of May" in saved.model_dump_json()


async def test_after_a_restart_the_conversation_alone_answers_the_question(serve):
    ask = asks("ask_user", questions=[{"question": "Which dates?"}])
    server, manager = serve(Agent("a", "d", "i", FakeClient(ask, say("Booked."))))
    asked = await tell(manager, "book Madrid")
    server._asked.clear()  # what a new server knows
    assert (await tell(manager, "May", context_id=asked.context_id)).text == "Booked."
    saved = await server.store.load("a2a", asked.context_id)
    assert "May" in next(m.text() for m in saved.messages if m.role == "tool")


async def test_a_reply_to_an_old_task_never_answers_the_question_of_a_newer_one(serve):
    first, second = (asks("ask_user", questions=[{"question": q}]) for q in ("Which dates?", "Which hotel?"))
    second.tool_calls[0].id = "c-second"
    server, manager = serve(Agent("a", "d", "i", FakeClient(first, second, say("Let me see."))))
    old = await tell(manager, "book Madrid")
    new = await tell(manager, "a hotel instead", context_id=old.context_id)
    assert new.text == "Which hotel?" and new.task_id != old.task_id
    await tell(manager, "May", task_id=old.task_id)
    saved = await server.store.load("a2a", old.context_id)
    assert not any("May" in m.text() for m in saved.messages if m.role == "tool")


async def test_its_trace_says_which_run_called_it(serve):
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    served = Agent("Travel", "Knows trips.", "i", FakeClient(say("Madrid."), say("May."), say("Ok.")),
                   middlewares=[TracingMiddleware(tracer_provider=provider)])
    _, manager = serve(served)
    (tool,) = await manager.get_tools()
    # 1. Called by the tool: the run of whoever calls is on the served agent's turn.
    ctx = RunContext(user_id="ana", session_id="s")
    asked = ToolCallRecord(id="c1", tool_name=tool.name, parameters={"message": "where?"})
    assert (await tool.execute(asked, ToolContext(run_context=ctx))).success
    # 2. Who says nothing, or something that is not an id, is heard all the same.
    for odd in (None, "../x y"):
        assert (await tell(manager, "when?", source_id=odd)).state is A2AState.DONE
    turns = [s.attributes for s in exporter.get_finished_spans() if s.name == "invoke_agent Travel"]
    assert [a.get("max_ai.source_id") for a in turns] == [ctx.run_id, None, None]
    assert turns[0]["langfuse.trace.metadata.source_id"] == ctx.run_id != turns[0]["max_ai.run_id"]


@pytest.mark.parametrize("fails", [False, True])
async def test_who_calls_shows_only_the_run_of_the_agent_and_what_it_said(serve, fails):
    def traced() -> tuple[InMemorySpanExporter, TracingMiddleware]:
        exporter, provider = InMemorySpanExporter(), TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        return exporter, TracingMiddleware(tracer_provider=provider)

    # 1. An agent of ours calls another one of ours, each with its own traces.
    (theirs, serving), (ours, calling) = traced(), traced()
    _, manager = serve(Agent("Travel", "Knows trips.", "i", FakeClient(say("Madrid."), fail=9 * fails),
                             middlewares=[serving]))
    (tool,) = await manager.get_tools()
    client = FakeClient(asks(tool.name, message="where?"), say("Go to Madrid."))
    policy = AgentPolicy(permission=UserPermissions(mode=PermissionMode.ALWAYS_APPROVE))
    ctx = RunContext(user_id="ana", session_id="s")
    await Agent("Main", "Asks.", "i", client, toolset=[tool], policy=policy, middlewares=[calling]).run("go", ctx)
    # 2. The served one has the whole record; its run and the one that called it are on it.
    turn = next(s for s in theirs.get_finished_spans() if s.name == "invoke_agent Travel").attributes
    assert any(s.name.startswith("chat") for s in theirs.get_finished_spans())
    assert turn["max_ai.source_id"] == ctx.run_id
    # 3. Who calls has one step: both runs and the answer, and nothing of what the other did.
    spans = ours.get_finished_spans()
    assert sorted(s.name.split()[0] for s in spans) == ["chat", "chat", "execute_tool", "invoke_agent"]
    called = next(s for s in spans if s.name.startswith("execute_tool")).attributes
    assert called["max_ai.run_id"] == ctx.run_id
    assert called["langfuse.observation.metadata.sub_agent_id"] == turn["max_ai.run_id"] != ctx.run_id
    assert (A2AServer.FAILED if fails else "Madrid.") in called["gen_ai.tool.call.result"]


@pytest.mark.parametrize(("given", "traces"), [(None, "False"), ("true", "True")])
def test_the_sdk_does_not_trace_its_own_steps_unless_asked(given, traces):
    name = "OTEL_INSTRUMENTATION_A2A_SDK_ENABLED"
    env = {key: value for key, value in os.environ.items() if key != name} | ({name: given} if given else {})
    # Read once, when the SDK is imported: a new process.
    code = "import max_ai.interface.a2a; from a2a.utils import telemetry; print(telemetry.otel_enabled)"
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], env=env, capture_output=True, text=True)
    assert done.stdout.strip() == traces, done.stderr
