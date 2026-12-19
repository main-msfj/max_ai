"""The server to try an agent: a message, what is told, an approval, a stop,
the background task that ends by itself, and the spans of each turn."""

from __future__ import annotations

import asyncio
import json
import typing as t
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import httpx
import pytest
import uvicorn
from sse_starlette.sse import AppStatus

from max_ai.agents import Agent
from max_ai.base.memory import Fact
from max_ai.capabilities.memory import LocalMemory
from max_ai.capabilities.middleware import TracingMiddleware
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.capabilities.tools.bash import BashTool
from max_ai.config import setting
from max_ai.core.messages import AssistantMessage, Message, ToolCall
from max_ai.core.model.session import SessionInfo
from max_ai.interface.server import AgentServer, Talk
from max_ai.types.run_context import RunContext
from tests.middleware.fakes import FakeClient, say


def bash(command: str, **more: t.Any) -> AssistantMessage:
    call = ToolCall(id="c1", tool_name="bash", parameters={"command": command, "description": "d", **more})
    return AssistantMessage(source="llm", content="", tool_calls=[call])


class Listener:
    """What ``/events`` told, as it comes."""

    def __init__(self, http: httpx.AsyncClient, session: str) -> None:
        self.http, self.session = http, session
        self.seen: list[tuple[str, dict[str, t.Any]]] = []

    async def listen(self) -> None:
        async with self.http.stream("GET", f"/sessions/{self.session}/events") as response:
            name = ""
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    self.seen.append((name, json.loads(line[5:])))

    def told(self, kind: str) -> list[dict[str, t.Any]]:
        return [data for name, data in self.seen if name == kind]

    async def until(self, kind: str, times: int = 1) -> dict[str, t.Any]:
        for _ in range(200):
            if len(self.told(kind)) >= times:
                return self.told(kind)[times - 1]
            await asyncio.sleep(0.05)
        raise AssertionError(f"never told {kind!r}: {[name for name, _ in self.seen]}")


@asynccontextmanager
async def serving(tmp_path: Path, *replies: AssistantMessage) -> AsyncIterator[tuple[AgentServer, httpx.AsyncClient, Listener]]:
    """An agent served on this machine, and who listens to session ``s1``."""
    # sse-starlette keeps "the server is closing" for the whole process, and reads it
    # from whichever server took the signals: here each test says it for its own.
    AppStatus.disable_automatic_graceful_drain()
    AppStatus.should_exit = False
    (tmp_path / "work").mkdir()
    agent = Agent("a", "d", "i", FakeClient(*replies), toolset=[BashTool()],
                  sandbox=LocalSandbox(str(tmp_path / "work")), middlewares=[TracingMiddleware()])
    served = AgentServer(agent, SQLiteSessionStore(tmp_path / "s.db"))
    # Port 0: any free one, on this machine only.
    server = uvicorn.Server(uvicorn.Config(served.app, host="127.0.0.1", port=0, log_level="warning"))
    run = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=20, trust_env=False) as http:
            listener = Listener(http, "s1")
            ear = asyncio.create_task(listener.listen())
            await asyncio.sleep(0.2)
            try:
                yield served, http, listener
            finally:
                ear.cancel()
                with suppress(asyncio.CancelledError):
                    await ear
    finally:
        # Closed even when the test fails: no server is left running for the next one.
        AppStatus.should_exit = server.should_exit = True
        await run


async def test_a_message_is_answered_told_and_saved_with_its_spans(tmp_path):
    async with serving(tmp_path, say("hello")) as (served, http, listener):
        sent = await http.post("/sessions/s1/messages", json={"text": "hi"})
        assert sent.status_code == 202 and sent.json() == {"session_id": "s1"}
        done = await listener.until("done")
        assert done["text"] == "hello" and done["finish_reason"] == "stop"
        # 1. Every event of the turn was told, the model's text among them.
        assert {"model_call", "model_stream_chunk"} <= {name for name, _ in listener.seen}
        # 2. The conversation is saved for its user.
        saved = await served.store.load("user", "s1")
        assert saved is not None and saved.messages[-1].text() == "hello"
        # 3. The turn and its spans are kept and given.
        turns = (await http.get("/sessions/s1/spans")).json()["turns"]
        assert len(turns) == 1 and turns[0]["parent_id"] is None and len(turns[0]["spans"]) > 1


async def test_a_call_that_waits_is_approved_once_and_the_turn_goes_on(tmp_path):
    async with serving(tmp_path, bash("echo hi"), say("done it")) as (served, http, listener):
        await http.post("/sessions/s1/messages", json={"text": "run it"})
        waiting = await listener.until("waiting")
        assert [(c["call_id"], c["tool_name"], c["needs"]) for c in waiting["calls"]] == [("c1", "bash", "approval")]
        # 1. A call that does not wait is refused.
        refused = await http.post("/sessions/s1/approve", json={"call_id": "zz", "approve": True})
        assert refused.status_code == 400
        # 2. Approved: the turn goes on by itself, and no rule is kept.
        approved = await http.post("/sessions/s1/approve", json={"call_id": "c1", "approve": True})
        assert approved.json() == {"waiting": []}
        assert (await listener.until("done"))["text"] == "done it"
        assert served.agent.policy.permission.allow == []


async def test_a_denied_call_does_not_run(tmp_path):
    async with serving(tmp_path, bash("cp /dev/null made"), say("ok")) as (_, http, listener):
        await http.post("/sessions/s1/messages", json={"text": "run it"})
        await listener.until("waiting")
        await http.post("/sessions/s1/approve", json={"call_id": "c1", "approve": False})
        await listener.until("done")
        assert not (tmp_path / "work" / "made").exists()


async def test_who_arrives_late_is_told_the_calls_that_wait(tmp_path):
    async with serving(tmp_path, bash("echo hi")) as (_, http, listener):
        await http.post("/sessions/s1/messages", json={"text": "run it"})
        await listener.until("waiting")
        late = Listener(http, "s1")
        ear = asyncio.create_task(late.listen())
        try:
            assert (await late.until("waiting"))["calls"][0]["call_id"] == "c1"
        finally:
            ear.cancel()


async def test_a_background_task_that_ends_starts_its_own_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.5)
    replies = (bash("sleep 0.2; echo hi", background=True), say("started"), say("the task ended"))
    async with serving(tmp_path, *replies) as (_, http, listener):
        await http.post("/sessions/s1/messages", json={"text": "run it"})
        await listener.until("waiting")
        approved = await http.post("/sessions/s1/approve", json={"call_id": "c1", "approve": True})
        assert approved.status_code == 202
        assert (await listener.until("done"))["text"] == "started"
        # Nobody writes: the server tells the model, and who listens sees that turn.
        assert (await listener.until("done", 2))["text"] == "the task ended"


async def test_a_stopped_turn_closes_its_calls_and_the_conversation_goes_on(tmp_path):
    async with serving(tmp_path, bash("sleep 30"), say("after")) as (served, http, listener):
        await http.post("/sessions/s1/messages", json={"text": "run it"})
        await listener.until("waiting")
        await http.post("/sessions/s1/approve", json={"call_id": "c1", "approve": True})
        await listener.until("tool_call")
        assert (await http.post("/sessions/s1/stop")).json() == {"stopped": True}
        await listener.until("stopped")
        assert served.talks["s1"].ctx.tool_state.records["c1"].is_consumed
        await http.post("/sessions/s1/messages", json={"text": "and now"})
        assert (await listener.until("done"))["text"] == "after"


async def test_what_cannot_be_served_is_refused(tmp_path):
    async with serving(tmp_path) as (_, http, _listener):
        assert (await http.post("/sessions/a b/messages", json={"text": "x"})).status_code == 400
        assert (await http.post("/sessions/s1/messages", json={})).json() == {"error": "text is needed"}
        assert (await http.post("/sessions/s1/answer", json={"call_id": "c1"})).status_code == 400
        # No route changes permissions or settings.
        assert (await http.post("/sessions/s1/permissions", json={})).status_code == 404
        assert (await http.post("/sessions/s1/tasks/stop", json={"type": "nope", "id": "1"})).status_code == 400


def test_without_a_store_the_conversations_go_to_the_users_folder(tmp_path):
    agent = Agent("my agent", "d", "i", FakeClient())
    store = AgentServer(agent).store
    assert isinstance(store, SQLiteSessionStore)
    assert store.path == setting.max_ai_home / "sessions" / "my_agent.db"
    assert store.path.parent.stat().st_mode & 0o777 == 0o700 and store.path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("user", ["a b", "../x", ""])
def test_a_user_that_cannot_be_a_key_is_refused(tmp_path, user):
    with pytest.raises(ValueError, match="user_id"):
        AgentServer(Agent("a", "d", "i", FakeClient()), SQLiteSessionStore(tmp_path / "s.db"), user)


async def test_the_users_memory_is_shown_without_the_model(tmp_path):
    # The agent has no memory: the server reads the one it is given, of its own user.
    memory = LocalMemory(tmp_path / "memory")
    await memory.update("marvin", Fact(name="uses-uv", type="user", description="Uses uv", content="Never pip."))
    await memory.update("sofia", Fact(name="other", type="user", description="Not his", content="x"))
    served = AgentServer(Agent("a", "d", "i", FakeClient()), SQLiteSessionStore(tmp_path / "s.db"), "marvin", memory)
    assert [fact.name for fact in await served.facts()] == ["uses-uv"]
    fact = await served.fact("uses-uv")
    assert fact is not None and fact.content == "Never pip."
    assert await served.fact("missing") is None


async def test_without_a_memory_the_server_says_so(tmp_path):
    served = AgentServer(Agent("a", "d", "i", FakeClient()), SQLiteSessionStore(tmp_path / "s.db"))
    with pytest.raises(ValueError, match="no memory"):
        await served.facts()


async def test_the_history_the_sessions_and_the_tasks_are_given(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.5)
    replies = (bash("sleep 30", background=True), say("started"), say("after"))
    async with serving(tmp_path, *replies) as (served, http, listener):
        await http.post("/sessions/s1/messages", json={"text": "run it"})
        await listener.until("waiting")
        await http.post("/sessions/s1/approve", json={"call_id": "c1", "approve": True})
        await listener.until("done")
        # 1. The history is the conversation as it is kept.
        history = (await http.get("/sessions/s1")).json()
        assert history["session_id"] == "s1" and history["messages"][-1]["content"] == "started"
        # 2. The saved conversations of the user.
        assert [s["session_id"] for s in (await http.get("/sessions")).json()["sessions"]] == ["s1"]
        # 3. Its background task, stopped by the user: no turn starts for it.
        tasks = (await http.get("/sessions/s1/tasks")).json()["tasks"]
        assert [(task["type"], task["state"]) for task in tasks] == [("bash", "running")]
        stopped = await http.post("/sessions/s1/tasks/stop", json={"type": "bash", "id": tasks[0]["id"]})
        assert stopped.json() == {"stopped": True}
        assert (await http.get("/sessions/s1/tasks")).json()["tasks"][0]["state"] == "stopped"
        await asyncio.sleep(1.5)
        assert len(listener.told("done")) == 1
        assert (await http.post("/sessions/s1/tasks/stop", json={"type": "bash", "id": "zz"})).status_code == 400
        # 4. Deleted: it is no longer among the saved ones.
        assert (await http.delete("/sessions/s1")).json() == {"deleted": True}
        assert (await http.get("/sessions")).json()["sessions"] == []


async def test_a_host_in_this_process_is_told_the_events_themselves(tmp_path):
    (tmp_path / "work").mkdir()
    agent = Agent("a", "d", "i", FakeClient(bash("echo hi"), say("done it")), toolset=[BashTool()],
                  sandbox=LocalSandbox(str(tmp_path / "work")))
    served = AgentServer(agent, SQLiteSessionStore(tmp_path / "s.db"))
    served.start()
    talk = await served.open("s1")
    told: list[t.Any] = []

    async def listen() -> None:
        async for said in served.listen(talk):
            told.append(said)

    ear = asyncio.create_task(listen())
    await asyncio.sleep(0)
    served.send(talk, "run it")
    await turn(talk)
    assert told[-1]["event_type"] == "waiting" and not isinstance(told[0], dict)
    # "Always" is the host's to give: the rule is kept in what the user chose.
    assert await served.approve(talk, "c1", True, always=True) is True
    await turn(talk)
    assert told[-1]["text"] == "done it" and agent.policy.permission.allow == ["bash(echo hi)"]
    ear.cancel()
    await served.close()


async def test_a_web_page_and_a_name_that_is_not_this_machine_are_refused(tmp_path):
    async with serving(tmp_path, say("hello")) as (served, http, _listener):
        # 1. A name pointed at this machine by somebody else.
        assert (await http.get("/sessions", headers={"host": "evil.example"})).status_code == 400
        # 2. A page in a browser: it says where it comes from, and no turn starts.
        page = {"origin": "http://evil.example"}
        sent = await http.post("/sessions/s1/messages", json={"text": "hi"}, headers=page)
        assert sent.status_code == 400 and served.talks["s1"].job is None
        assert (await http.post("/sessions/s1/approve", json={"call_id": "c1"}, headers=page)).status_code == 400
        assert (await http.get("/sessions", headers=page)).status_code == 400


async def turn(talk: Talk) -> asyncio.Task[None]:
    """Wait for the turn that runs in ``talk``, and give it back."""
    job = talk.job
    assert job is not None
    await job
    return job


class Store(SQLiteSessionStore):
    """A store that can fail, or do something in the middle of a save."""

    broken = False
    during: t.Callable[[], None] | None = None  # called once, while the save runs

    async def save(self, ctx: RunContext, removed: t.Sequence[Message] = ()) -> SessionInfo:
        during, self.during = self.during, None
        if during is not None:
            during()
        if self.broken:
            raise OSError("disk full")
        return await super().save(ctx, removed)


async def hosted(tmp_path: Path, *replies: AssistantMessage) -> tuple[AgentServer, Store, list[t.Any], asyncio.Task[None]]:
    """A server used from this process, with who listens to session ``s1``."""
    (tmp_path / "work").mkdir()
    agent = Agent("a", "d", "i", FakeClient(*replies), sandbox=LocalSandbox(str(tmp_path / "work")))
    store = Store(tmp_path / "s.db")
    served = AgentServer(agent, store)
    talk = await served.open("s1")
    told: list[t.Any] = []

    async def listen() -> None:
        async for said in served.listen(talk):
            told.append(said)

    ear = asyncio.create_task(listen())
    await asyncio.sleep(0)
    return served, store, told, ear


async def test_two_requests_at_once_open_one_conversation(tmp_path):
    served, _store, _told, ear = await hosted(tmp_path)
    first, second = await asyncio.gather(served.open("s2"), served.open("s2"))
    assert first is second
    ear.cancel()
    await served.close()


async def test_a_turn_that_cannot_be_saved_says_so(tmp_path):
    served, store, told, ear = await hosted(tmp_path, say("hello"))
    talk = await served.open("s1")
    store.broken = True
    served.send(talk, "hi")
    await turn(talk)
    assert told[-1]["event_type"] == "failed" and "could not be saved: disk full" in told[-1]["error"]
    ear.cancel()
    await served.close()


async def test_a_message_that_comes_during_the_last_save_is_answered(tmp_path):
    served, store, told, ear = await hosted(tmp_path, say("one"), say("two"))
    talk = await served.open("s1")
    store.during = lambda: served.send(talk, "and this?")
    served.send(talk, "hi")
    first = await turn(talk)
    # The turn was over when it came: one more starts by itself and reads it.
    await asyncio.sleep(0)
    assert talk.job is not first
    await turn(talk)
    assert [said["text"] for said in told if isinstance(said, dict) and said["event_type"] == "done"] == ["one", "two"]
    ear.cancel()
    await served.close()


async def test_a_turn_that_failed_is_not_started_again_for_what_is_written(tmp_path):
    served, store, told, ear = await hosted(tmp_path, say("one"), say("two"))
    talk = await served.open("s1")
    # It could not be saved and a message came meanwhile: told, and nothing starts by itself.
    store.broken = True
    store.during = lambda: served.send(talk, "and this?")
    served.send(talk, "hi")
    failed = await turn(talk)
    await asyncio.sleep(0)
    assert talk.job is failed and told[-1]["event_type"] == "failed"
    assert talk.ctx.inbox == ["and this?"]
    ear.cancel()
    await served.close()


async def test_who_writes_on_hearing_done_leaves_one_turn_running(tmp_path):
    served, store, _told, ear = await hosted(tmp_path, say("one"), say("two"), say("three"))
    talk = await served.open("s1")
    started: list[asyncio.Task[None] | None] = []

    async def answer_at_once() -> None:
        async for said in served.listen(talk):
            if isinstance(said, dict) and said["event_type"] == "done" and not started:
                served.send(talk, "third")
                started.append(talk.job)

    quick = asyncio.create_task(answer_at_once())
    await asyncio.sleep(0)
    # "second" comes during the last save; on hearing done the listener writes "third".
    store.during = lambda: served.send(talk, "second")
    served.send(talk, "first")
    await turn(talk)
    await asyncio.sleep(0.05)
    # The turn the listener started is the only one: it reads "second" too.
    assert started and talk.job is started[0]
    await turn(talk)
    assert not talk.ctx.inbox
    quick.cancel()
    ear.cancel()
    await served.close()


async def test_stopping_while_calls_wait_closes_them_and_the_conversation_goes_on(tmp_path):
    (tmp_path / "work").mkdir()
    agent = Agent("a", "d", "i", FakeClient(bash("echo hi"), say("fine")), toolset=[BashTool()],
                  sandbox=LocalSandbox(str(tmp_path / "work")))
    served = AgentServer(agent, SQLiteSessionStore(tmp_path / "s.db"))
    talk = await served.open("s1")
    told: list[t.Any] = []

    async def listen() -> None:
        async for said in served.listen(talk):
            told.append(said)

    ear = asyncio.create_task(listen())
    await asyncio.sleep(0)
    served.send(talk, "run it")
    await turn(talk)
    assert told[-1]["event_type"] == "waiting"
    # No turn runs: the call that waits is given up, told and saved.
    await served.stop(talk)
    await asyncio.sleep(0)
    assert told[-1] == {"event_type": "stopped"} and served.waiting(talk.ctx) == []
    saved = await served.store.load("user", "s1")
    assert saved is not None and "interrupted" in saved.messages[-1].text().lower()
    # The next message is answered as any other.
    served.send(talk, "never mind")
    await turn(talk)
    done = told[-1]
    assert done["text"] == "fine" and done["model_calls"] == 1
    assert done["compactions"] == 0 and done["by_harness"] is False
    ear.cancel()
    await served.close()


async def test_a_turn_is_saved_once_and_a_full_conversation_takes_no_more(tmp_path, monkeypatch):
    replies = (bash("echo one"), bash("echo two"), say("done"), say("again"))
    served, store, told, ear = await hosted(tmp_path, *replies)
    saves: list[int] = []
    store.during = None
    kept = store.save

    async def counted(ctx: RunContext, removed: t.Sequence[Message] = ()) -> SessionInfo:
        saves.append(len(ctx.messages))
        return await kept(ctx, removed)

    monkeypatch.setattr(store, "save", counted)
    talk = await served.open("s1")
    # 1. Two rounds of tools and an answer: one save, when the turn ended.
    served.send(talk, "go")
    await turn(talk)
    assert len(saves) == 1 and told[-1]["compactions_left"] == setting.harness_session_compactions
    # 2. The whole conversation is given as it is saved.
    assert [m.role for m in await served.history(talk)] == [m.role for m in talk.ctx.messages]
    # 3. At its maximum length no new message is taken, and nothing runs.
    talk.ctx.compaction.compactions = setting.harness_session_compactions
    with pytest.raises(ValueError, match="maximum length"):
        served.send(talk, "more")
    assert not talk.busy and len(saves) == 1
    ear.cancel()
    await served.close()


async def test_a_stop_during_the_last_save_still_tells_how_the_turn_ended(tmp_path):
    served, store, told, ear = await hosted(tmp_path, say("hello"))
    talk = await served.open("s1")
    # The user stops while the turn is being saved: it ends by itself and says so.
    stops: list[asyncio.Future[None]] = []
    store.during = lambda: stops.append(asyncio.ensure_future(served.stop(talk)))
    served.send(talk, "hi")
    await turn(talk)
    await asyncio.sleep(0)
    assert told[-1]["event_type"] == "done" and not talk.busy
    ear.cancel()
    await served.close()


async def test_a_turn_that_ends_after_the_host_left_starts_no_watch(tmp_path):
    served, _store, _told, ear = await hosted(tmp_path, say("hello"))
    talk = await served.open("s1")
    talk.ctx.mcp_tasks["t1"] = {}
    served.send(talk, "hi")
    served.leave(talk)
    await turn(talk)
    assert talk.watch is None
    # Opened again, it is watched again.
    assert (await served.open("s1")).watch is not None
    ear.cancel()
    await served.close()


async def test_a_saved_conversation_that_expects_tasks_is_watched_when_opened(tmp_path):
    served, store, _told, ear = await hosted(tmp_path)
    ctx = RunContext(user_id=served.user_id, session_id="s3")
    ctx.mcp_tasks["t1"] = {}
    await store.save(ctx)
    talk = await served.open("s3")
    assert talk.watch is not None
    # Opened again: the same watch, not a second one.
    watch = talk.watch
    assert (await served.open("s3")).watch is watch
    served.leave(talk)
    ear.cancel()
    await served.close()


async def test_a_conversation_the_host_left_is_watched_no_more(tmp_path):
    served, _store, _told, ear = await hosted(tmp_path)
    talk = await served.open("s1")
    talk.watch = asyncio.create_task(asyncio.sleep(60))
    watch = talk.watch
    served.leave(talk)
    await asyncio.sleep(0)
    assert watch.cancelled() and talk.watch is None and "s1" not in served.talks
    ear.cancel()
    await served.close()
