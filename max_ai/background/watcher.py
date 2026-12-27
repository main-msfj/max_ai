"""The watch a host keeps over the background tasks of a conversation."""

from __future__ import annotations

import logging
import time
import typing as t
from collections.abc import AsyncGenerator

from ..base.sandbox import TaskStatus
from ..config import setting
from ..types.run_context import RunContext
from .task import BackgroundTask, BackgroundType

if t.TYPE_CHECKING:
    from ..agents.agent import Agent

logger = logging.getLogger(__name__)


class BackgroundWatcher:
    """While nobody writes, looks at the background tasks a conversation
    expects and gives out each one that ended, once."""

    def __init__(self, agent: Agent) -> None:
        self.agent = agent

    async def watch(self, ctx: RunContext) -> AsyncGenerator[BackgroundTask]:
        told: set[tuple[BackgroundType, str]] = set()
        tasks: list[BackgroundTask] = []
        # 1. One look after each wait: 5 s, 10 s, 20 s, then every 30 s, past the task time.
        #    A call that goes on in this program is given out as soon as it ends.
        for wait in self._all_waits(ctx):
            until, early = time.monotonic() + wait, True
            # 2. A call that ends before does not use up the wait: the rest is waited too.
            while early:
                if self.expected(ctx) <= told:
                    return
                early = await self.agent.host_tasks.wait(ctx, max(0.0, until - time.monotonic()))
                tasks = await self.look(ctx)
                # 3. Each one that no longer runs is given out once.
                for task in tasks:
                    if task.state is not TaskStatus.RUNNING and (task.type, task.id) not in told:
                        told.add((task.type, task.id))
                        yield task
        # 4. The last look is done: the ones still running are said, and nobody asks again.
        for task in tasks:
            if task.state is TaskStatus.RUNNING:
                yield task

    @staticmethod
    def expected(ctx: RunContext) -> set[tuple[BackgroundType, str]]:
        """Every background task ``ctx`` waits for, of any kind."""
        expected = {(BackgroundType.BASH, key) for key in ctx.tasks}
        expected |= {(BackgroundType.MCP, key) for key in ctx.mcp_tasks}
        expected |= {(BackgroundType.A2A, key) for key in ctx.a2a_tasks}
        expected |= {(BackgroundType.HOST, key) for key in ctx.host_tasks}
        return expected

    def _all_waits(self, ctx: RunContext) -> t.Iterator[float]:
        """``waits``, and more while a call goes on in this program: it always
        ends, at its own time limit."""
        yield from self.waits()
        while self.agent.host_tasks.running(ctx):
            yield setting.harness_task_watch_max_seconds

    @staticmethod
    def waits() -> list[float]:
        """Each wait twice the one before, never longer than the cap, until
        the task time has passed: the last look sees how a task at its limit ended."""
        waits: list[float] = []
        wait = min(setting.harness_task_watch_seconds, setting.harness_task_watch_max_seconds)
        total = 0.0
        while total < setting.harness_task_seconds:
            waits.append(wait)
            total += wait
            wait = min(wait * 2, setting.harness_task_watch_max_seconds)
        return waits

    async def look(self, ctx: RunContext) -> list[BackgroundTask]:
        """How the tasks are now; nothing when a call waits for the user, or the look fails."""
        records = ctx.tool_state.records.values()
        if any(record.is_pending_approval or record.is_awaiting_input for record in records):
            return []
        try:
            return await self.agent.background(ctx)
        except Exception:  # noqa: BLE001 — a look that fails is tried at the next wait
            logger.warning("The background tasks could not be read", exc_info=True)
            return []
