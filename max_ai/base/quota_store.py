"""Where what each user spends is kept: outside the agent, for all their conversations.

The store only adds up; ``BudgetMiddleware`` has the limits. ``add`` must be
atomic: two turns of the same user may charge at the same time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from pydantic import BaseModel

from ..core.model.quota import QuotaPeriod, Spent
from .component import CoreLifecycleComponent
from .session_store import validate_id


class CoreQuotaStore(CoreLifecycleComponent[BaseModel], ABC):
    """One total per user and period. A backend writes two hooks: ``_read`` and ``_add``."""

    component_type = "quota_store"

    async def read(self, user_id: str, period: QuotaPeriod, now: datetime) -> Spent | None:
        """What ``user_id`` spent in the period open now; None when none is."""
        validate_id("user_id", user_id)
        await self._ensure_connected()
        spent = await self._read(user_id, period)
        return spent if spent is not None and spent.is_open(period, now) else None

    async def add(self, user_id: str, period: QuotaPeriod, usd: float, now: datetime) -> Spent:
        """Add ``usd`` and return the total; when the period is over, a new one starts."""
        validate_id("user_id", user_id)
        await self._ensure_connected()
        return await self._add(user_id, period, usd, now)

    # -------- BACKEND HOOKS -----------------------------------------------------------
    @abstractmethod
    async def _read(self, user_id: str, period: QuotaPeriod) -> Spent | None:
        """The last total kept, also when its period is over."""

    @abstractmethod
    async def _add(self, user_id: str, period: QuotaPeriod, usd: float, now: datetime) -> Spent:
        """Add to the period, or start it again when it is over, in one atomic step."""


__all__ = ["CoreQuotaStore"]
