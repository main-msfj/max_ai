"""Usage as JSON files: ``<base>/<user_id>.json`` → ``{period: spent}``."""

from __future__ import annotations

import asyncio
import json
import os
import typing as t
from datetime import datetime
from pathlib import Path

from ....base.quota_store import CoreQuotaStore
from ....core.model.quota import QuotaPeriod, Spent
from ._model import LocalQuotaStoreConfig


class LocalQuotaStore(CoreQuotaStore):
    """One small file per user. ``add`` is atomic within one process (a lock
    per user, atomic file writes); several processes sharing the folder
    need a database-backed store instead."""

    component_schema = LocalQuotaStoreConfig
    component_provider_override = "max_ai.capabilities.quota_store.local.LocalQuotaStore"

    def __init__(self, base_path: str | Path) -> None:
        super().__init__()
        self.base_path = Path(base_path)
        self._locks: dict[str, asyncio.Lock] = {}

    def _to_config(self) -> LocalQuotaStoreConfig:
        return LocalQuotaStoreConfig(base_path=str(self.base_path))

    @classmethod
    def _from_config(cls, config: LocalQuotaStoreConfig) -> LocalQuotaStore:
        return cls(config.base_path)

    def _path(self, user_id: str) -> Path:
        return self.base_path / f"{user_id}.json"

    # -------- BACKEND HOOKS -----------------------------------------------------------
    async def _read(self, user_id: str, period: QuotaPeriod) -> Spent | None:
        kept = (await asyncio.to_thread(_load, self._path(user_id))).get(period.value)
        return Spent.model_validate(kept) if kept is not None else None

    async def _add(self, user_id: str, period: QuotaPeriod, usd: float, now: datetime) -> Spent:
        async with self._locks.setdefault(user_id, asyncio.Lock()):
            path = self._path(user_id)
            periods = await asyncio.to_thread(_load, path)
            total = Spent(usd=usd, started_at=now)
            if period.value in periods:
                last = Spent.model_validate(periods[period.value])
                if last.is_open(period, now):
                    total = Spent(usd=last.usd + usd, started_at=last.started_at)
            periods[period.value] = total.model_dump(mode="json")
            await asyncio.to_thread(_write_atomic, path, json.dumps(periods))
            return total


def _load(path: Path) -> dict[str, t.Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _write_atomic(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, path)
