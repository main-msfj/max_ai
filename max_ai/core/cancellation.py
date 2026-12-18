"""How whoever runs an agent stops its turn."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager


class CancellationToken:
    """Stops one turn: ``agent.run(..., cancellation=token)`` and, from anywhere,
    ``token.cancel()``. Another thread may call it. It cannot be used again:
    each turn takes a new one."""

    def __init__(self) -> None:
        self._cancelled = False
        self._lock = threading.Lock()
        self._stop: Callable[[], object] | None = None  # stops what the turn waits for now

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            if self._stop is not None:
                self._stop()

    def is_cancelled(self) -> bool:
        return self._cancelled

    @contextmanager
    def stopping(self) -> Generator[None]:
        """While inside, ``cancel()`` cancels what this task waits for."""
        task, loop = asyncio.current_task(), asyncio.get_running_loop()
        assert task is not None
        inside, asked = True, False

        def now() -> None:
            # Run by the loop: the task is waiting, so it hears it right there.
            nonlocal asked
            if inside and not asked:
                asked = True
                task.cancel()

        # 1. Cancelled before this step began: it is stopped at its first wait.
        with self._lock:
            self._stop = lambda: loop.call_soon_threadsafe(now)
            if self._cancelled:
                self._stop()
        try:
            yield
        finally:
            # 2. Out of here nothing is cancelled: that code is not the turn's.
            inside = False
            with self._lock:
                self._stop = None
            if asked:
                task.uncancel()
