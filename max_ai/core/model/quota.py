"""What a user may spend: a total per week, and a part of it in each 5 hours."""

from __future__ import annotations

import enum
from datetime import datetime, timedelta

from pydantic import BaseModel, Field

from ...types.completions import Usage


class QuotaPeriod(enum.StrEnum):
    """Each one starts with what the user spends first and ends after its length."""

    WINDOW = "5-hour"
    WEEK = "weekly"

    @property
    def length(self) -> timedelta:
        return timedelta(hours=5) if self is QuotaPeriod.WINDOW else timedelta(days=7)

    def limit(self, usd_per_week: float) -> float:
        """What fits in it: a window has a day's part of the week, not to spend it all at once."""
        return usd_per_week / 7 if self is QuotaPeriod.WINDOW else usd_per_week


class Price(BaseModel):
    """What a model costs, in USD per million tokens."""

    input: float = Field(ge=0)
    output: float = Field(ge=0)
    cached: float | None = Field(default=None, ge=0)  # input read from the cache; None: as any input

    def cost(self, usage: Usage) -> float:
        cached = self.input if self.cached is None else self.cached
        fresh = usage.tokens_input - usage.tokens_cached
        return (fresh * self.input + usage.tokens_cached * cached + usage.tokens_output * self.output) / 1_000_000


class Spent(BaseModel):
    """What a user spent in the period that is open."""

    usd: float = Field(ge=0)
    started_at: datetime

    def is_open(self, period: QuotaPeriod, now: datetime) -> bool:
        return now < self.started_at + period.length


class QuotaUsed(BaseModel):
    """One bar for the user: how full a period is and when it starts again."""

    percent: int = 0
    resets_at: datetime | None = None  # None: nothing spent, it has not started


__all__ = ["Price", "QuotaPeriod", "QuotaUsed", "Spent"]
