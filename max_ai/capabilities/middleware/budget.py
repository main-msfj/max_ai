"""What each user may spend: a total per week and a part of it in each 5 hours.

    BudgetMiddleware(
        usd_per_week=7,                                            # and 1 in each 5 hours
        prices={"model-name": Price(input=1, output=4, cached=0.1)},  # USD per million tokens
        store=LocalQuotaStore("data/quota"),
    )

Every model call of the user counts, in any conversation: the agent's, its
subagents', the summary's, the memory's and the judge's. An agent called over
A2A does not: whoever serves it pays for it.

Before each model call the two totals are read: with one used up, the call does
not happen and the turn ends with ``finish_reason="budget_exceeded"``, saying
when the user can go on. What a call cost is known when it ends, so the last one
may go a little over. At 80 % the user is warned, once per period.

A call costs what its provider says (OpenRouter does), else what ``prices`` says.
One that is cut halfway costs an estimate: what went in and what it had written.
Every model needs its price: without it the agent is not built.
"""

from __future__ import annotations

import asyncio
import json
import typing as t
from collections.abc import AsyncGenerator
from datetime import datetime, timezone

from pydantic import Field

from ...base.middleware import (
    CoreMiddleware,
    MiddlewareConfig,
    ModelCall,
    NextModel,
    NextStream,
    NextTool,
    NextTurn,
)
from ...base.quota_store import CoreQuotaStore
from ...core.event_type import QuotaWarningEvent
from ...core.model.quota import Price, QuotaPeriod, QuotaUsed
from ...core.tokenizer import default_counter
from ...types.completions import LLMChunk, LLMResponse, Usage

if t.TYPE_CHECKING:
    from ...core.event_type import CoreEvent
    from ...types.run_context import RunContext
    from ...types.tool_call import ToolCallRecord, ToolResult


class BudgetConfig(MiddlewareConfig):
    """What a user may spend and where it is counted."""

    usd_per_week: float = Field(gt=0)
    prices: dict[str, Price] = Field(description="One for each model, by its name.")
    store: dict[str, t.Any] = Field(description="A CoreQuotaStore.")


class BudgetMiddleware(CoreMiddleware):
    """Stops a user who has spent what they may."""

    component_provider_override = "max_ai.capabilities.middleware.BudgetMiddleware"
    component_schema = BudgetConfig
    stop_message = "Budget exceeded"
    EXCEEDED: t.ClassVar[str] = "budget_exceeded"
    WARN_AT: t.ClassVar[float] = 0.8  # part of a limit
    USED_UP: t.ClassVar[str] = "Your {period} limit is used up. You can go on at {at:%Y-%m-%d %H:%M} UTC."
    NO_PRICE: t.ClassVar[str] = "BudgetMiddleware has no price for {model!r}: add it to prices."

    def __init__(self, usd_per_week: float, prices: dict[str, Price], store: CoreQuotaStore) -> None:
        if usd_per_week <= 0:
            raise ValueError("usd_per_week must be more than 0")
        self.usd_per_week = usd_per_week
        self.prices = prices
        self.store = store
        # user → warnings their turn has not told yet; a subagent's call leaves them here too.
        self._warnings: dict[str, list[QuotaWarningEvent]] = {}

    def _to_config(self) -> BudgetConfig:
        return BudgetConfig(
            usd_per_week=self.usd_per_week, prices=self.prices,
            store=self.store.serialize().model_dump(exclude_none=True),
        )

    @classmethod
    def _from_config(cls, config: MiddlewareConfig) -> BudgetMiddleware:
        config = BudgetConfig.model_validate(config.model_dump())
        return cls(config.usd_per_week, config.prices, CoreQuotaStore.deserialize(config.store))

    def check_models(self, models: list[str]) -> None:
        for model in models:
            if model not in self.prices:
                raise ValueError(self.NO_PRICE.format(model=model))

    # -------- FOR THE HOST -------------------------------------------------------------
    async def used(self, user_id: str) -> dict[QuotaPeriod, QuotaUsed]:
        """The user's two bars: how full each period is and when it starts again."""
        now, bars = self.now(), dict[QuotaPeriod, QuotaUsed]()
        for period in QuotaPeriod:
            spent = await self.store.read(user_id, period, now)
            bars[period] = QuotaUsed() if spent is None else QuotaUsed(
                percent=min(100, self._percent(spent.usd, period.limit(self.usd_per_week))),
                resets_at=spent.started_at + period.length,
            )
        return bars

    # -------- COUNT AND STOP -----------------------------------------------------------
    @staticmethod
    def now() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _percent(usd: float, limit: float) -> int:
        return int(round(100 * usd / limit, 6))  # 0.3 three times is 90, not 89.99

    async def _check(self, ctx: RunContext, call: ModelCall) -> None:
        """No call when a limit is used up, nor to a model without a price."""
        # 1. It never spends without counting.
        if call.model not in self.prices:
            raise self.stop(self.NO_PRICE.format(model=call.model), self.EXCEEDED)
        # 2. Used up: with both, the one that ends later says when to go on.
        full = [
            (bar.resets_at, period) for period, bar in (await self.used(ctx.user_id)).items()
            if bar.percent >= 100 and bar.resets_at is not None
        ]
        if full:
            at, period = max(full)
            raise self.stop(self.USED_UP.format(period=period, at=at), self.EXCEEDED)

    async def _count(self, ctx: RunContext, model: str, usage: Usage) -> None:
        """What a call cost, added to what its user has spent."""
        cost = usage.cost_usd
        if cost is None:
            if model not in self.prices:
                raise self.stop(self.NO_PRICE.format(model=model), self.EXCEEDED)
            cost = self.prices[model].cost(usage)
        # A turn stopped just now still pays the whole charge, in both periods.
        await asyncio.shield(self._charge(ctx.user_id, cost))

    async def _count_cut(self, ctx: RunContext, call: ModelCall, written: str) -> None:
        """A call that was cut never says what it used: it is counted here."""
        counter = default_counter()
        tools = json.dumps([tool.model_dump(mode="json") for tool in call.tools])
        await self._count(ctx, call.model, Usage(
            tokens_input=counter.count_messages(call.messages) + counter.count_text(tools),
            tokens_output=counter.count_text(written),
        ))

    async def _charge(self, user_id: str, usd: float) -> None:
        now = self.now()
        for period in QuotaPeriod:
            spent = await self.store.add(user_id, period, usd, now)
            # The call that passes the mark warns, and no other: once per period.
            limit = period.limit(self.usd_per_week)
            if spent.usd - usd < self.WARN_AT * limit <= spent.usd < limit:
                self._warnings.setdefault(user_id, []).append(QuotaWarningEvent(
                    source="budget", period=period, percent=self._percent(spent.usd, limit),
                    resets_at=spent.started_at + period.length,
                ))

    # -------- THE FOUR PLACES ----------------------------------------------------------
    async def turn(self, ctx: RunContext, call_next: NextTurn) -> AsyncGenerator[CoreEvent]:
        async for event in call_next():
            yield event
            for warning in self._warnings.pop(ctx.user_id, []):
                yield warning

    async def model(self, ctx: RunContext, call: ModelCall, call_next: NextModel) -> LLMResponse:
        await self._check(ctx, call)
        try:
            result = await call_next(call)
        except asyncio.CancelledError:
            await self._count_cut(ctx, call, "")
            raise
        await self._count(ctx, call.model, result.usage)
        return result

    async def stream(
        self, ctx: RunContext, call: ModelCall, call_next: NextStream
    ) -> AsyncGenerator[LLMChunk]:
        await self._check(ctx, call)
        written, counted = "", False
        try:
            async for chunk in call_next(call):
                written += chunk.content + (chunk.thinking or "") + chunk.writing
                if chunk.is_complete:
                    counted = True
                    await self._count(ctx, call.model, chunk.usage or Usage())
                yield chunk
        except (asyncio.CancelledError, GeneratorExit):
            if not counted:
                await self._count_cut(ctx, call, written)
            raise

    async def tool(self, ctx: RunContext, record: ToolCallRecord, call_next: NextTool) -> ToolResult | None:
        # The judge calls its model by itself: what it used is on the call it read.
        before = record.judged  # from an earlier turn, already counted
        try:
            return await call_next(record)
        finally:
            judged = record.judged
            if judged is not None and judged is not before and judged.usage is not None:
                await self._count(ctx, judged.model, judged.usage)


__all__ = ["BudgetConfig", "BudgetMiddleware"]
