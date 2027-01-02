"""The tool calls that go on in this program after their turn stopped waiting for them."""

from __future__ import annotations

import asyncio
import typing as t
from dataclasses import dataclass, field

from ..base.sandbox import TaskStatus
from ..config import setting
from ..types.completions import Usage
from ..types.tool_call import ToolResult
from ..types.tools import ToolKind

if t.TYPE_CHECKING:
    from ..base.tools import CoreTool
    from ..types.run_context import RunContext

Key = tuple[str, str, str]  # the user, the session, the tool call


@dataclass
class Held:
    """One call that goes on after its turn."""

    task: asyncio.Task[ToolResult]
    mcp: bool  # counted against the user's limit of MCP calls; subagents have their own
    stopped: bool = False  # by the user
    used: Usage = field(default_factory=Usage)  # by a subagent: told with its end
    left: RunContext | None = None  # a subagent's conversation: the tasks it left running


class HostTasks:
    """Holds each call under its user, session and call id, so an answer can
    only reach the conversation that asked. ``ctx.host_tasks`` says which ones a
    conversation expects; ``ctx`` itself is never kept. All of it is in memory:
    what still runs when the program closes is lost."""

    def __init__(self) -> None:
        self._held: dict[Key, Held] = {}

    def keep(
        self, ctx: RunContext, call_id: str, tool: CoreTool, label: str, task: asyncio.Task[ToolResult]
    ) -> str | None:
        """Hold a call that still runs, and return its name: ``label``, numbered when
        another has it. None: the user has too many MCP calls already."""
        mcp = tool.kind is ToolKind.MCP
        if mcp:
            mine = [one for key, one in self._held.items() if key[0] == ctx.user_id and one.mcp]
            if sum(not one.task.done() for one in mine) >= setting.harness_background_calls:
                return None
        name, number = label, 1
        while name in ctx.host_tasks.values():
            number += 1
            name = f"{label} #{number}"
        self._held[self._key(ctx, call_id)] = Held(task, mcp)
        ctx.host_tasks[call_id] = name
        return name

    def leave(self, ctx: RunContext, call_id: str, child: RunContext, used: Usage) -> bool:
        """Keep what a subagent used and the tasks it left until its end is told.
        False: it is not here, so its turn still waits for it."""
        held = self._held.get(self._key(ctx, call_id))
        if held is None:
            return False
        held.left, held.used = child, used
        return True

    def state(self, ctx: RunContext, call_id: str) -> TaskStatus:
        """How a call is; LOST when this program does not have it."""
        held = self._held.get(self._key(ctx, call_id))
        if held is None:
            return TaskStatus.LOST
        if not held.task.done():
            return TaskStatus.RUNNING
        return TaskStatus.STOPPED if held.stopped else TaskStatus.DONE

    def take(self, ctx: RunContext, call_id: str) -> tuple[ToolResult, Usage] | None:
        """The result of a call that ended and what it used, forgotten here and
        in ``ctx``; None: it was lost."""
        ctx.host_tasks.pop(call_id, None)
        held = self._held.pop(self._key(ctx, call_id), None)
        if held is None:
            return None
        # 1. The tasks a subagent left are this conversation's to watch now.
        if held.left is not None:
            ctx.tasks.update(held.left.tasks)
            ctx.mcp_tasks.update(held.left.mcp_tasks)
            ctx.a2a_tasks.update(held.left.a2a_tasks)
        if held.task.cancelled():
            return ToolResult.cancelled_during_execution(call_id), held.used
        if (error := held.task.exception()) is not None:
            return ToolResult.execution_error(call_id, str(error)), held.used
        # 2. It became a task of its MCP server: this conversation expects that one now.
        result = held.task.result()
        if kept := result.metadata.get("mcp_task"):
            ctx.mcp_tasks[kept["task_id"]] = kept
        return result, held.used

    async def stop(self, ctx: RunContext, call_id: str) -> None:
        """Stop a call that runs. It stays expected: the next turn tells the model."""
        held = self._held.get(self._key(ctx, call_id))
        if held is not None and not held.task.done():
            held.stopped = True
            held.task.cancel()
            await asyncio.wait({held.task})

    def running(self, ctx: RunContext) -> set[asyncio.Task[ToolResult]]:
        """The calls of this conversation that still run."""
        found = (self._held.get(self._key(ctx, call_id)) for call_id in ctx.host_tasks)
        return {held.task for held in found if held is not None and not held.task.done()}

    async def wait(self, ctx: RunContext, seconds: float) -> bool:
        """Wait ``seconds``. True: a call of this conversation ended before."""
        if running := self.running(ctx):
            ended, _ = await asyncio.wait(running, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
            return bool(ended)
        await asyncio.sleep(seconds)
        return False

    async def close(self) -> None:
        """Stop every call that still runs, of every conversation."""
        tasks = [held.task for held in self._held.values()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._held.clear()

    @staticmethod
    def _key(ctx: RunContext, call_id: str) -> Key:
        return ctx.user_id, ctx.session_id or ctx.run_id, call_id
