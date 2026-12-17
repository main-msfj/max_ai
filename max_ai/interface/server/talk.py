"""One conversation while the server is up, and what its listeners are told."""

from __future__ import annotations

import asyncio
import typing as t
from dataclasses import dataclass, field

from ...background import BackgroundType
from ...base.loop import LoopState
from ...core.cancellation import CancellationToken
from ...core.event_type import CoreEvent
from ...types.run_context import RunContext

Sent = dict[str, t.Any]  # something said as JSON
Told = CoreEvent | Sent  # what who listens is told: an event, or how the turn ended
Begun = tuple[t.AsyncIterator[CoreEvent], LoopState, CancellationToken]  # a turn the agent started by itself


@dataclass
class Talk:
    """One conversation while the server is up."""

    ctx: RunContext
    job: asyncio.Task[None] | None = None  # the turn that runs now
    watch: asyncio.Task[None] | None = None  # who waits for its background tasks
    cancellation: CancellationToken = field(default_factory=CancellationToken)  # stops that turn
    left: bool = False  # the host left it: nothing more starts by itself
    listeners: list[asyncio.Queue[Told]] = field(default_factory=list[asyncio.Queue[Told]])
    # Tasks the user stopped, not told to the model yet.
    stopped: set[tuple[BackgroundType, str]] = field(default_factory=set[tuple[BackgroundType, str]])

    @property
    def busy(self) -> bool:
        return self.job is not None and not self.job.done()

    def tell(self, told: Told) -> None:
        for queue in self.listeners:
            queue.put_nowait(told)
