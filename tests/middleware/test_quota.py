"""What a user may spend is shared by all their conversations, in any process."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from max_ai.agents import Agent
from max_ai.capabilities.compaction.summary import SummaryCompaction
from max_ai.capabilities.memory import LocalMemory
from max_ai.capabilities.middleware import BudgetMiddleware, Price
from max_ai.capabilities.quota_store import LocalQuotaStore
from max_ai.capabilities.tools.function_as_tool import FunctionAsTool
from max_ai.capabilities.tools.spawn_agent import SpawnAgentTool
from max_ai.config import setting
from max_ai.core.cancellation import CancellationToken
from max_ai.core.event_type import QuotaWarningEvent
from max_ai.core.harness.permission import AgentPolicy, Judge, JudgeVerdict, UserPermissions
from max_ai.core.messages import AssistantMessage, Message, ToolCall, UserMessage
from max_ai.core.middleware.chain import MiddlewareChain
from max_ai.core.model.quota import QuotaPeriod, QuotaUsed
from max_ai.types.completions import LLMChunk, Usage
from max_ai.types.permission import PermissionMode
from max_ai.types.run_context import RunContext

from .fakes import FakeClient, call, get_weather, say

MONDAY = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
WINDOW, WEEK = QuotaPeriod.WINDOW, QuotaPeriod.WEEK


class Clock:
    now = MONDAY


@pytest.fixture(autouse=True)
def clock(monkeypatch) -> type[Clock]:
    monkeypatch.setattr(Clock, "now", MONDAY)
    monkeypatch.setattr(BudgetMiddleware, "now", staticmethod(lambda: Clock.now))
    return Clock


def at(usd: float) -> dict[str, Price]:
    """Prices with which every call of the fake model costs ``usd``: it reads 1,000 tokens."""
    return {"fake-model": Price(input=1000 * usd, output=0), "m": Price(input=1, output=1)}  # m: the judge


def make_agent(tmp_path, client: FakeClient, usd: float = 0.25, **options) -> Agent:
    budget = BudgetMiddleware(7, at(usd), LocalQuotaStore(tmp_path / "quota"))
    return Agent("a", "d", "i", client, middlewares=[budget], **options)


def budget_of(agent: Agent) -> BudgetMiddleware:
    return next(one for one in agent.middlewares if isinstance(one, BudgetMiddleware))


async def ask(agent: Agent, user: str = "ana", session: str = "s"):
    state = await agent.run("hola", RunContext(user_id=user, session_id=session))
    await agent.close()
    return state


async def test_a_window_is_a_day_s_part_of_the_week_and_both_fill_with_the_same_spending(tmp_path, clock):
    client = FakeClient()
    # A new agent and a new conversation each time: what is spent lives in the store.
    async def one(session: str):
        return await ask(make_agent(tmp_path, client), session=session)

    # 1. 7 a week is 1 in each window: four calls of 0.25, and the fifth does not happen.
    ends = [(await one(f"s{n}")).finish_reason for n in range(5)]
    assert ends == ["stop"] * 4 + ["budget_exceeded"] and client.calls == 4
    said = await one("s9")
    assert said.message is not None and said.message.text() == "Your 5-hour limit is used up. You can go on at 2026-12-21 14:00 UTC."
    # 2. The bars, as the user sees them; another user has their own.
    budget = budget_of(make_agent(tmp_path, client))
    assert await budget.used("ana") == {
        WINDOW: QuotaUsed(percent=100, resets_at=MONDAY + timedelta(hours=5)),
        WEEK: QuotaUsed(percent=14, resets_at=MONDAY + timedelta(days=7)),
    }
    assert await budget.used("beto") == {WINDOW: QuotaUsed(), WEEK: QuotaUsed()}
    # 3. Five hours later there is a new window; the week goes on adding.
    clock.now = MONDAY + timedelta(hours=5)
    assert (await one("s10")).finish_reason == "stop"
    bars = await budget.used("ana")
    assert (bars[WINDOW].percent, bars[WEEK].percent) == (25, 17)


async def test_the_week_stops_too_and_starts_again_seven_days_later(tmp_path, clock):
    client = FakeClient()
    for n in range(7):  # a whole window each time
        assert (await ask(make_agent(tmp_path, client, usd=1))).finish_reason == "stop"
        clock.now += timedelta(hours=6)
    last = await ask(make_agent(tmp_path, client, usd=1))
    assert last.finish_reason == "budget_exceeded" and client.calls == 7
    assert last.message is not None and last.message.text() == "Your weekly limit is used up. You can go on at 2026-12-28 09:00 UTC."
    clock.now = MONDAY + timedelta(days=7)
    assert (await ask(make_agent(tmp_path, client, usd=1))).finish_reason == "stop"


async def test_near_the_limit_the_user_is_warned_once(tmp_path):
    agent, told = make_agent(tmp_path, FakeClient(), usd=0.3), []
    for _ in range(3):  # 30, 60 and 90 %
        events = agent.run_stream_events("hola", RunContext(user_id="ana", session_id="s"))
        told.append([event.text async for event in events if isinstance(event, QuotaWarningEvent)])
    assert told == [[], [], ["You have used 90% of your 5-hour limit. It starts again at 2026-12-21 14:00 UTC."]]


async def test_the_subagents_and_the_judge_count(tmp_path, monkeypatch):
    class Sure(Judge):
        async def safe(self, request, tool, description, parameters, files=None):  # type: ignore[override]
            return JudgeVerdict(safe=0.97, usage=Usage(tokens_input=420, tokens_output=1, cost_usd=0.05))

    monkeypatch.setattr(Judge, "configured", classmethod(lambda cls: Sure("m")))
    spawn = AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="s-0", tool_name=SpawnAgentTool.TOOL_NAME, parameters={"description": "helps", "task": "Lima"})
    ])
    options = {
        "toolset": [FunctionAsTool(get_weather), SpawnAgentTool()],
        "policy": AgentPolicy(permission=UserPermissions(mode=PermissionMode.AUTO)),
    }
    # 1. Four model calls of 0.10, two of them the subagent's, and its judge.
    client = FakeClient(spawn, call("Lima"), say("24"), say("24 grados"))
    agent = make_agent(tmp_path, client, usd=0.10, **options)
    assert (await ask(agent)).finish_reason == "stop"
    spent = await budget_of(agent).store.read("ana", WEEK, MONDAY)
    assert spent is not None and spent.usd == pytest.approx(4 * 0.10 + 0.05)
    # 2. The subagent uses the limit up: the parent can't go on either.
    client = FakeClient(spawn, call("Lima"), say("never"))
    assert (await ask(make_agent(tmp_path, client, usd=0.30, **options))).finish_reason == "budget_exceeded"
    assert client.calls == 2


def test_an_agent_with_a_model_without_a_price_is_not_built(tmp_path, monkeypatch):
    budget = BudgetMiddleware(7, {"another": Price(input=1, output=1)}, LocalQuotaStore(tmp_path))
    with pytest.raises(ValueError, match="no price for 'fake-model'"):
        Agent("a", "d", "i", FakeClient(), middlewares=[budget])
    # The model that writes the summaries needs its own.
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    monkeypatch.setattr(setting, "summary_model", "small")
    with pytest.raises(ValueError, match="no price for 'small'"):
        make_agent(tmp_path, FakeClient())
    # And the judge.
    monkeypatch.setattr(setting, "summary_model", "")
    monkeypatch.setattr(setting, "harness_judge_model", "judge-1")
    with pytest.raises(ValueError, match="no price for 'judge-1'"):
        make_agent(tmp_path, FakeClient())


@pytest.mark.parametrize("cost, kept", [(0.07, 0.07), ({"total_cost": 0.07}, None), (None, None)])
def test_only_a_cost_that_is_a_number_is_read(cost, kept):
    said = FakeClient().normalize_usage_stats({"prompt_tokens": 10, "completion_tokens": 1, "cost": cost})
    assert (said.tokens_input, said.cost_usd) == (10, kept)


async def test_a_turn_stopped_during_the_charge_still_pays_both_periods(tmp_path):
    class SlowStore(LocalQuotaStore):
        async def _add(self, user_id, period, usd, now):
            await asyncio.sleep(0.2)
            return await super()._add(user_id, period, usd, now)

    agent, token = make_agent(tmp_path, FakeClient()), CancellationToken()
    store = budget_of(agent).store = SlowStore(tmp_path / "slow")
    running = asyncio.create_task(agent.run("hola", RunContext(user_id="ana", session_id="s"), cancellation=token))
    while not budget_of(agent).store._locks and not running.done():  # type: ignore[attr-defined]
        await asyncio.sleep(0.01)  # until the first period is written
    token.cancel()
    await asyncio.wait_for(running, 5)
    await asyncio.sleep(0.6)
    spent = [await store.read("ana", period, MONDAY) for period in QuotaPeriod]
    assert [one.usd if one else None for one in spent] == [0.25, 0.25]


def test_a_call_costs_its_tokens_with_the_cache_apart():
    usage = Usage(tokens_input=1000, tokens_cached=800, tokens_output=100)
    assert Price(input=2, output=10, cached=0.5).cost(usage) == pytest.approx((200 * 2 + 800 * 0.5 + 100 * 10) / 1e6)
    assert Price(input=2, output=10).cost(usage) == pytest.approx((1000 * 2 + 100 * 10) / 1e6)
    # Added up, what a provider said is not lost.
    assert (usage + Usage(cost_usd=0.5)).cost_usd == 0.5 and (usage + usage).cost_usd is None


async def test_what_the_provider_says_wins_over_the_price(tmp_path):
    class Says(FakeClient):
        async def complete(self, messages, tools, output_format):  # type: ignore[override]
            result = await super().complete(messages, tools, output_format)
            return result.model_copy(update={"usage": Usage(tokens_input=1000, cost_usd=0.07)})

    agent = make_agent(tmp_path, Says())
    await ask(agent)
    spent = await budget_of(agent).store.read("ana", WEEK, MONDAY)
    assert spent is not None and spent.usd == pytest.approx(0.07)


@pytest.mark.parametrize("stream", [True, False])
async def test_a_call_cut_halfway_costs_an_estimate(tmp_path, stream):
    class Slow(FakeClient):
        async def complete(self, messages, tools, output_format):  # type: ignore[override]
            await asyncio.sleep(30)
            raise AssertionError("it is cut before")

        async def complete_stream(self, messages, tools, output_format):  # type: ignore[override]
            yield LLMChunk(content="uno dos tres cuatro", is_complete=False)
            await asyncio.sleep(30)

    agent, token = make_agent(tmp_path, Slow()), CancellationToken()
    budget = budget_of(agent)
    budget.prices = {"fake-model": Price(input=1, output=100_000)}  # what it wrote is seen apart
    ctx = RunContext(user_id="ana", session_id="s")

    async def turn() -> None:
        if stream:
            async for _ in agent.run_stream_events("hola", ctx, stream=True, cancellation=token):
                pass
        else:
            await agent.run("hola", ctx, cancellation=token)

    running = asyncio.create_task(turn())
    await asyncio.sleep(0.3)
    token.cancel()
    await asyncio.wait_for(running, 5)
    spent = await budget.store.read("ana", WEEK, MONDAY)
    assert spent is not None and spent.usd > 0
    assert (spent.usd > 0.3) is stream  # the four words, 0.1 a token; whole answers show nothing


async def test_a_call_that_failed_costs_nothing(tmp_path):
    agent = make_agent(tmp_path, FakeClient(fail=9))
    with pytest.raises(Exception, match="provider down"):
        await ask(agent)
    assert await budget_of(agent).store.read("ana", WEEK, MONDAY) is None


async def test_charges_at_once_are_not_lost(tmp_path):
    store = LocalQuotaStore(tmp_path)
    await asyncio.gather(*(store.add("ana", WEEK, 0.5, MONDAY) for _ in range(50)))
    spent = await store.read("ana", WEEK, MONDAY)
    assert spent is not None and spent.usd == 25


def test_the_budget_travels_with_the_agent(tmp_path):
    spec = budget_of(make_agent(tmp_path, FakeClient())).serialize()
    back = BudgetMiddleware.deserialize(spec.model_dump_json())
    assert (back.usd_per_week, back.prices) == (7, at(0.25)) and back.store.serialize() == LocalQuotaStore(tmp_path / "quota").serialize()
    with pytest.raises(ValueError, match="more than 0"):
        BudgetMiddleware(0, at(1), LocalQuotaStore(tmp_path))


async def test_the_summary_and_the_memory_count(tmp_path):
    budget = BudgetMiddleware(7, at(0.10), LocalQuotaStore(tmp_path / "quota"))
    ctx, chain = RunContext(user_id="ana", session_id="s"), MiddlewareChain([budget])
    old: list[Message] = [UserMessage(source="ana", content="armar un scraper")]
    client = FakeClient(say('{"goal": "armar un scraper"}'), say('{"facts": []}'))
    await SummaryCompaction().reduce(old, client, None, ctx, chain)
    await LocalMemory(tmp_path / "memory").keep("ana", old, client, "", ctx=ctx, middleware=chain)
    spent = await budget.store.read("ana", WEEK, MONDAY)
    assert client.calls == 2 and spent is not None and spent.usd == pytest.approx(0.20)
