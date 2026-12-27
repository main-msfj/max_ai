"""The tool calls that go on in this program after their turn stopped waiting for them."""

from __future__ import annotations

import asyncio
import typing as t

from ..base.sandbox import TaskStatus
from ..config import setting
from ..types.tool_call import ToolResult

if t.TYPE_CHECKING:
    from ..types.run_context import RunContext

Key = tuple[str, str, str]  # the user, the session, the tool call


class HostTasks:
    """Holds each call under its user, session and call id, so an answer can
    only reach the conversation that asked. ``ctx.host_tasks`` says which ones a
    conversation expects; ``ctx`` itself is never kept. All of it is in memory:
    what still runs when the program closes is lost."""

    def __init__(self) -> None:
        self._tasks: dict[Key, asyncio.Task[ToolResult]] = {}
        self._stopped: set[Key] = set()  # the ones the user stopped

    def keep(self, ctx: RunContext, call_id: str, name: str, task: asyncio.Task[ToolResult]) -> bool:
        """Hold a call that still runs. False: the user has too many already."""
        running = [key for key, one in self._tasks.items() if key[0] == ctx.user_id and not one.done()]
        if len(running) >= setting.harness_background_calls:
            return False
        self._tasks[self._key(ctx, call_id)] = task
        ctx.host_tasks[call_id] = name
        return True

    def state(self, ctx: RunContext, call_id: str) -> TaskStatus:
        """How a call is; LOST when this program does not have it."""
        key = self._key(ctx, call_id)
        task = self._tasks.get(key)
        if task is None:
            return TaskStatus.LOST
        if not task.done():
            return TaskStatus.RUNNING
        return TaskStatus.STOPPED if key in self._stopped else TaskStatus.DONE

    def take(self, ctx: RunContext, call_id: str) -> ToolResult | None:
        """The result of a call that ended, forgotten here and in ``ctx``; None: it was lost."""
        key = self._key(ctx, call_id)
        ctx.host_tasks.pop(call_id, None)
        self._stopped.discard(key)
        task = self._tasks.pop(key, None)
        if task is None:
            return None
        if task.cancelled():
            return ToolResult.cancelled_during_execution(call_id)
        if (error := task.exception()) is not None:
            return ToolResult.execution_error(call_id, str(error))
        # It became a task of its MCP server: this conversation expects that one now.
        result = task.result()
        if kept := result.metadata.get("mcp_task"):
            ctx.mcp_tasks[kept["task_id"]] = kept
        return result

    async def stop(self, ctx: RunContext, call_id: str) -> None:
        """Stop a call that runs. It stays expected: the next turn tells the model."""
        key = self._key(ctx, call_id)
        task = self._tasks.get(key)
        if task is not None and not task.done():
            self._stopped.add(key)
            task.cancel()
            await asyncio.wait({task})

    def running(self, ctx: RunContext) -> set[asyncio.Task[ToolResult]]:
        """The calls of this conversation that still run."""
        found = (self._tasks.get(self._key(ctx, call_id)) for call_id in ctx.host_tasks)
        return {task for task in found if task is not None and not task.done()}

    async def wait(self, ctx: RunContext, seconds: float) -> bool:
        """Wait ``seconds``. True: a call of this conversation ended before."""
        if running := self.running(ctx):
            ended, _ = await asyncio.wait(running, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
            return bool(ended)
        await asyncio.sleep(seconds)
        return False

    async def close(self) -> None:
        """Stop every call that still runs, of every conversation."""
        for task in self._tasks.values():
            task.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        self._tasks.clear()
        self._stopped.clear()

    @staticmethod
    def _key(ctx: RunContext, call_id: str) -> Key:
        return ctx.user_id, ctx.session_id or ctx.run_id, call_id
