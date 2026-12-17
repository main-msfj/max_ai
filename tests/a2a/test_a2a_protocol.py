"""The same tool and manager against a real A2A agent: the SDK's own server,
spoken to over HTTP inside this process (no socket is opened)."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from a2a.helpers.proto_helpers import new_task_from_user_message, new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events.event_queue_v2 import EventQueue
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types.a2a_pb2 import AgentCapabilities, AgentCard, AgentInterface, AgentSkill
from starlette.applications import Starlette

from max_ai.agents import Agent
from max_ai.background import BackgroundTask, BackgroundType, BackgroundWatcher
from max_ai.base import A2ASecret
from max_ai.base.sandbox import TaskStatus
from max_ai.base.tools import ToolContext
from max_ai.capabilities.a2a import A2AAgentConfig, A2AClientManager, A2AState, A2ATool
from max_ai.config import setting
from max_ai.core.messages import AssistantMessage, ToolCall
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord
from max_ai.types.tools import ToolApprovalMode
from tests.middleware.fakes import FakeClient
from tests.middleware.fakes import say as answer

URL = "http://localhost:9000"


class Billing(AgentExecutor):
    """An agent that answers at once, asks back, or works until it is let go."""

    def __init__(self) -> None:
        self.go = asyncio.Event()  # set: the slow task may end

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        said = context.get_user_input()
        # 1. A quick question is answered with a message: no task.
        if said.startswith("quick"):
            await event_queue.enqueue_event(new_text_message("It is 40 USD.", context_id=context.context_id))
            return
        # 2. Anything else is a task.
        if context.current_task is None and context.message is not None:
            await event_queue.enqueue_event(new_task_from_user_message(context.message))
        updater = TaskUpdater(event_queue, context.task_id or "", context.context_id or "")
        if said.startswith("refund it"):
            await updater.requires_input(updater.new_agent_message([_part("Which invoice?")]))
            return
        await updater.start_work()
        if said.startswith("slow"):
            await self.go.wait()
        await updater.add_artifact([_part(f"Done: {said}")], name="answer")
        await updater.complete()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await TaskUpdater(event_queue, context.task_id or "", context.context_id or "").cancel()


def _part(text: str):
    from a2a.helpers.proto_helpers import new_text_part

    return new_text_part(text)


@pytest.fixture
async def agent(monkeypatch):
    """The agent served in this process, and the headers each request to it carried."""
    card = AgentCard(
        name="Billing", description="Answers questions about invoices.", version="1",
        supported_interfaces=[AgentInterface(url=f"{URL}/", protocol_binding="JSONRPC", protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain"], default_output_modes=["text/plain"],
        skills=[AgentSkill(id="refund", name="refund", description="Starts a refund.", tags=["billing"])],
    )
    executor = Billing()
    handler = DefaultRequestHandlerV2(executor, InMemoryTaskStore(), card)
    served = Starlette(routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/")])
    seen: list[dict[str, str]] = []

    async def app(scope, receive, send):
        if scope["type"] == "http":
            seen.append({name.decode(): value.decode() for name, value in scope["headers"]})
        await served(scope, receive, send)

    def http(config: A2AAgentConfig) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), timeout=config.timeout_seconds)

    monkeypatch.setattr(A2AClientManager, "http", staticmethod(http))
    manager = A2AClientManager()
    manager.use_secrets({"BILLING_TOKEN": "tok-SECRET"})
    manager.add_agent(A2AAgentConfig(
        agent_id="billing", url=URL, secret=A2ASecret(type="bearer", keys=["BILLING_TOKEN"]),
        wait_seconds=1,
    ))
    yield manager, executor, seen
    executor.go.set()
    await manager.disconnect_all()


async def say(tool: A2ATool, ctx: RunContext, message: str, **more: str):
    record = ToolCallRecord(id="call-1", tool_name=tool.name, parameters={"message": message, **more})
    return await tool.execute(record, ToolContext(ctx))


async def test_a_real_agent_answers_at_once_asks_back_and_goes_on_in_the_same_conversation(agent):
    manager, _, seen = agent
    (tool,) = await manager.get_tools()
    ctx = RunContext(session_id="s1")
    assert tool.description == "Answers questions about invoices.\n- refund: Starts a refund."
    # 1. A direct answer: nothing is left running.
    result = await say(tool, ctx, "quick: how much is invoice 7?")
    assert result.success and "It is 40 USD." in result.result and ctx.a2a_tasks == {}
    # 2. The card is read without the secret; every call to the agent carries it.
    assert "authorization" not in seen[0]
    assert all(headers["authorization"] == "Bearer tok-SECRET" for headers in seen[1:])
    # 3. It asks back; the answer goes to that task, which then ends with its result.
    result = await say(tool, ctx, "refund it")
    assert result.success and "Which invoice?" in result.result
    waiting = result.result.split("task_id=")[1].split(".")[0]
    result = await say(tool, ctx, "invoice 7", task_id=waiting)
    assert result.success and "Done: invoice 7" in result.result
    # A task the agent does not have is its error, told to the model.
    result = await say(tool, ctx, "invoice 8", task_id="no-such-task")
    assert not result.success and "billing" in result.error


async def test_a_real_task_is_left_running_looked_at_collected_and_cancelled(agent):
    manager, executor, _ = agent
    (tool,) = await manager.get_tools()
    ctx = RunContext(session_id="s1")
    # 1. The agent keeps working: the call comes back at once with the task kept.
    result = await asyncio.wait_for(say(tool, ctx, "slow: rebuild the ledger"), 5)
    (key,) = ctx.a2a_tasks
    task_id = key.removeprefix("billing/")
    assert result.success and result.result == A2ATool.STARTED.format(id=task_id)
    assert await manager.collect_tasks(ctx) == [] and key in ctx.a2a_tasks
    # 2. When it ends, collecting gives its result and forgets it.
    executor.go.set()
    for _ in range(50):
        ended = await manager.collect_tasks(ctx)
        if ended:
            break
        await asyncio.sleep(0.05)
    (kept, answer), = ended
    assert kept.task_id == task_id and answer is not None
    assert answer.state is A2AState.DONE and answer.text == "Done: slow: rebuild the ledger"
    assert ctx.a2a_tasks == {}
    # 3. Another one is cancelled: it stays until collected, then says so.
    executor.go.clear()
    await say(tool, ctx, "slow: again")
    (task_id,) = ctx.a2a_tasks
    await manager.cancel_task(ctx, task_id)
    for _ in range(50):
        ended = await manager.collect_tasks(ctx)
        if ended:
            break
        await asyncio.sleep(0.05)
    assert ended[0][1] is not None and ended[0][1].state is A2AState.CANCELLED
    # 4. A task the agent never had is reported as lost.
    ctx.a2a_tasks["billing/nope"] = {"task_id": "nope", "agent_id": "billing", "tool_name": tool.name}
    assert [(item.task_id, found) for item, found in await manager.collect_tasks(ctx)] == [("nope", None)]


# -------- AS A PIECE OF THE AGENT -------------------------------------------------------
async def test_an_agent_given_a_remote_agent_has_its_tool_keeps_it_when_stored_and_closes_it(agent, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")  # loading a stored agent builds its client
    config = A2AAgentConfig(
        agent_id="billing", url=URL, secret=A2ASecret(type="bearer", keys=["BILLING_TOKEN"]),
        approval_mode=ToolApprovalMode.AUTO_APPROVED, wait_seconds=1,
    )
    asks = AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="c1", tool_name="agent_billing", parameters={"message": "quick: how much is invoice 7?"})])
    host = Agent("host", "Asks billing.", "Be brief.", FakeClient(asks, answer("40 USD")), a2a=[config])
    # 1. Making it reaches nobody; the turn finds the tool and the agent answers through it.
    assert host._a2a._remotes["billing"].client is None
    ctx = RunContext(user_id="u", session_id="s1")
    await host.run("how much is invoice 7?", ctx, secrets={"BILLING_TOKEN": "tok-SECRET"})
    said = [str(message.text()) for message in ctx.messages if message.role == "tool"]
    assert len(said) == 1 and "It is 40 USD." in said[0]
    # The prompt names it once, with the rules of talking to another agent.
    prompt = await host._prompt(ctx, await host._registry())
    assert prompt.count("<REMOTE_AGENTS>") == 1 and "`agent_billing`" in prompt and "for the user" in prompt
    # 2. Stored, it names the key and never its value; loaded, it is the same agent.
    stored = host.to_json()
    assert "tok-SECRET" not in stored and '"BILLING_TOKEN"' in stored
    assert Agent.from_json(stored).a2a == [config]
    # 3. Closing it closes the connection.
    await host.close()
    assert host._a2a._remotes["billing"].client is None


async def test_an_agent_whose_remote_agent_is_down_still_answers(monkeypatch):
    def refused(config: A2AAgentConfig) -> httpx.AsyncClient:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused")
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(A2AClientManager, "http", staticmethod(refused))
    host = Agent("host", "Asks billing.", "Be brief.", FakeClient(answer("hello")),
                 a2a=[A2AAgentConfig(agent_id="billing", url=URL)])
    ctx = RunContext(user_id="u", session_id="s1")
    await host.run("hi", ctx)
    assert ctx.messages[-1].text() == "hello"
    registry = await host._registry()
    assert registry.get("agent_billing") is None
    # No agent to talk to: the prompt says nothing about them.
    assert "<REMOTE_AGENTS>" not in await host._prompt(ctx, registry)
    await host.close()


async def test_the_host_sees_a_task_on_a_remote_agent_is_told_when_it_ends_and_can_stop_it(agent, monkeypatch):
    _, executor, _ = agent
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.05)
    monkeypatch.setattr(setting, "harness_task_seconds", 3)
    config = A2AAgentConfig(agent_id="billing", url=URL, wait_seconds=0.2)
    host = Agent("host", "Asks billing.", "Be brief.", FakeClient(), a2a=[config])
    (tool,) = await host._a2a.get_tools()
    ctx = RunContext(user_id="u", session_id="s1")
    # 1. A slow task is left running: the host sees it, named by what was asked.
    await say(tool, ctx, "slow: rebuild the ledger")
    (task_id,) = ctx.a2a_tasks
    running = BackgroundTask(BackgroundType.A2A, task_id, TaskStatus.RUNNING, "agent_billing: slow: rebuild the ledger")
    assert await host.background(ctx) == [running]
    # 2. It ends: the watcher gives it out once, and it stays for the turn that tells the model.
    executor.go.set()
    told = [task async for task in BackgroundWatcher(host).watch(ctx)]
    assert [(task.type, task.id, task.state) for task in told] == [(BackgroundType.A2A, task_id, TaskStatus.DONE)]
    assert task_id in ctx.a2a_tasks
    # 3. Another one is stopped from the host: marked as the user's doing, and no longer running.
    ctx.a2a_tasks.clear()
    executor.go.clear()
    await say(tool, ctx, "slow: again")
    (task_id,) = ctx.a2a_tasks
    (task,) = await host.background(ctx)
    await host.stop_background(ctx, task)
    assert ctx.a2a_tasks[task_id]["stopped"] is True
    for _ in range(50):
        (task,) = await host.background(ctx)
        if task.state is not TaskStatus.RUNNING:
            break
        await asyncio.sleep(0.05)
    assert task.state is TaskStatus.DONE
    await host.close()


async def test_a_task_that_ended_on_a_remote_agent_is_told_to_the_model_in_its_own_turn(agent):
    _, executor, _ = agent
    host = Agent("host", "Asks billing.", "Be brief.", FakeClient(answer("the ledger is rebuilt")),
                 a2a=[A2AAgentConfig(agent_id="billing", url=URL, wait_seconds=0.2)])
    (tool,) = await host._a2a.get_tools()
    ctx = RunContext(user_id="u", session_id="s1")
    # 1. A slow task is left running; while it runs there is nothing to tell.
    await say(tool, ctx, "slow: rebuild the ledger")
    assert [event async for event in host.tell_background(ctx)] == [] and ctx.messages == []
    # 2. It ends: the turn tells the model with a note of the harness, and forgets it.
    executor.go.set()
    for _ in range(50):
        if [event async for event in host.tell_background(ctx)]:
            break
        await asyncio.sleep(0.05)
    notes = [str(message.text()) for message in ctx.messages if message.role == "user"]
    assert len(notes) == 1 and "The task you left running with agent_billing ended" in notes[0]
    assert "Done: slow: rebuild the ledger" in notes[0] and ctx.a2a_tasks == {}
    assert ctx.messages[-1].text() == "the ledger is rebuilt"
    await host.close()


async def test_stopping_a_task_a_real_agent_already_ended_is_no_error_and_its_result_is_kept(agent):
    manager, executor, _ = agent
    (tool,) = await manager.get_tools()
    ctx = RunContext(session_id="s1")
    await say(tool, ctx, "slow: rebuild the ledger")
    (key,) = ctx.a2a_tasks
    # It ends by itself; the stop arrives late.
    executor.go.set()
    for _ in range(50):
        if await manager.collect_tasks(ctx, keep=True):
            break
        await asyncio.sleep(0.05)
    await manager.cancel_task(ctx, key)
    ((kept, answer),) = await manager.collect_tasks(ctx)
    assert kept.stopped and answer is not None
    assert answer.state is A2AState.DONE and answer.text == "Done: slow: rebuild the ledger"


async def test_an_agent_whose_card_names_its_inner_address_is_called_at_the_one_of_the_config(monkeypatch):
    # 1. The agent, behind a proxy: its card names the address it listens on.
    card = AgentCard(
        name="Billing", description="Answers questions about invoices.", version="1",
        supported_interfaces=[AgentInterface(url="http://agent:9000/", protocol_binding="JSONRPC", protocol_version="1.0")],
        capabilities=AgentCapabilities(streaming=False),
        default_input_modes=["text/plain"], default_output_modes=["text/plain"],
        skills=[AgentSkill(id="refund", name="refund", description="Starts a refund.", tags=["billing"])],
    )
    handler = DefaultRequestHandlerV2(Billing(), InMemoryTaskStore(), card)
    served = Starlette(routes=[*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/")])
    seen: list[dict[str, str]] = []

    async def app(scope, receive, send):
        if scope["type"] == "http":
            seen.append({name.decode(): value.decode() for name, value in scope["headers"]})
        await served(scope, receive, send)

    def http(config: A2AAgentConfig) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), timeout=config.timeout_seconds)

    monkeypatch.setattr(A2AClientManager, "http", staticmethod(http))
    manager = A2AClientManager()
    manager.use_secrets({"BILLING_TOKEN": "tok-SECRET"})
    manager.add_agent(A2AAgentConfig(
        agent_id="billing", url=URL, secret=A2ASecret(type="bearer", keys=["BILLING_TOKEN"]),
    ))
    # 2. It answers, and every request, the one with the secret too, went to the config's server.
    (tool,) = await manager.get_tools()
    result = await say(tool, RunContext(session_id="s1"), "quick: how much is invoice 7?")
    assert result.success and "It is 40 USD." in result.result
    assert {headers["host"] for headers in seen} == {"localhost:9000"}
    assert seen[-1]["authorization"] == "Bearer tok-SECRET"
    await manager.disconnect_all()
