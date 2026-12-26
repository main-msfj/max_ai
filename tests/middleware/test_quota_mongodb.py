"""MongoDBQuotaStore against a real MongoDB (skipped without MONGODB_URI)."""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from max_ai.agents import Agent
from max_ai.capabilities.middleware import BudgetMiddleware, Price
from max_ai.capabilities.quota_store.mongodb import MongoDBQuotaStore
from max_ai.core.model.quota import QuotaPeriod, Spent
from max_ai.types.run_context import RunContext

from .fakes import FakeClient

pytestmark = pytest.mark.skipif(not os.getenv("MONGODB_URI"), reason="needs MONGODB_URI")

MONDAY = datetime(2026, 12, 21, 9, 0, tzinfo=timezone.utc)
WINDOW = QuotaPeriod.WINDOW


@pytest.fixture
def collection() -> str:
    return f"quota_test_{uuid.uuid4().hex[:8]}"


async def test_charges_from_several_processes_are_never_lost(collection):
    # Two stores = two processes (or Lambdas) sharing the same database.
    first, second = MongoDBQuotaStore(collection=collection), MongoDBQuotaStore(collection=collection)
    async with first, second:
        await asyncio.gather(*(
            store.add("ana", WINDOW, 0.5, MONDAY) for _ in range(100) for store in (first, second)
        ))
        assert await first.read("ana", WINDOW, MONDAY) == Spent(usd=100, started_at=MONDAY)
        assert await second.read("beto", WINDOW, MONDAY) is None
        # Five hours later it is over, and what is spent then starts another.
        later = MONDAY + timedelta(hours=5)
        assert await first.read("ana", WINDOW, later) is None
        assert await first.add("ana", WINDOW, 0.25, later) == Spent(usd=0.25, started_at=later)
        await first._collection.drop()


async def test_a_limit_in_mongodb_stops_new_agent_instances(collection):
    store = MongoDBQuotaStore(collection=collection)
    prices = {"fake-model": Price(input=500, output=0)}  # 0.50 each call
    finish = []
    for _ in range(3):  # a new Agent per request, as in serverless
        agent = Agent("a", "d", "i", FakeClient(), middlewares=[BudgetMiddleware(7, prices, store)])
        finish.append((await agent.run("hola", RunContext(user_id="ana", session_id="s"))).finish_reason)
        await agent.close()
    assert finish == ["stop", "stop", "budget_exceeded"]
    await store._collection.drop()
    await store.disconnect()
