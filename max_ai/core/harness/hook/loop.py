"""Around the model: what our harness does before and after each call to it."""

import json
import logging
import typing as t

from mcp.types import CallToolResult

from ....background.host import HostTasks
from ....base.loop import AnyClient, LoopHook, LoopState
from ....base.memory import CoreMemory
from ....base.sandbox import SandboxCore, TaskState, TaskStatus
from ....capabilities.a2a import A2AClientManager, A2AState, A2ATool
from ....capabilities.a2a._model import A2AAnswer, A2ATask
from ....capabilities.mcp import MCPClientManager
from ....capabilities.mcp.task import MCPTask
from ....capabilities.tools.tasks import TaskOutputTool
from ....config import setting
from ....errors.middleware import StopRun
from ....types.run_context import RunContext
from ...messages import Message
from ...middleware.chain import MiddlewareChain
from ..permission import PermissionPolicy

logger = logging.getLogger(__name__)


class HarnessLoopHook(LoopHook):
    """Around the model: the memory index stays fresh, and the tasks that
    ended are told: the ones on the MCP servers, the ones other agents ran
    and bash's background ones."""

    TASK_ENDED: t.ClassVar[str] = "The task you left running with {tool} ended. Its result:\n{result}"
    TASK_LOST: t.ClassVar[str] = (
        "The task you left running with {tool} is no longer on its server; its result was lost."
    )
    TASK_STOPPED: t.ClassVar[str] = (
        "The task you left running with {tool} was stopped by the user.\n"
        "Do not start it again on your own. What it said last:\n{result}"
    )
    HOST_LOST: t.ClassVar[str] = (
        "The task you left running with {tool} was cut when the program closed; its result was lost."
    )
    AGENT_ASKS: t.ClassVar[str] = "The task you left running with {tool} stopped to ask something.\n{asks}"
    BACKGROUND_ENDED: t.ClassVar[str] = (
        "Background {state}.\nCommand: {command}\nIts last lines:\n{output}"
    )
    BACKGROUND_GONE: t.ClassVar[str] = (
        "Background task {id} is no longer in the sandbox; how it ended was lost.\n"
        "Command: {command}"
    )
    BACKGROUND_RUNNING: t.ClassVar[str] = "Background task {id} is still running.\nCommand: {command}"
    BACKGROUND_SLEPT: t.ClassVar[str] = (
        "Background task {id} is still running: it sleeps while the sandbox is off and goes on now.\n"
        "Command: {command}"
    )
    BACKGROUND_AGAIN: t.ClassVar[str] = (
        "\nIt did not finish its work. Tell the user, and ask whether to run it again; "
        "do not run it again on your own."
    )
    NOT_CONNECTED: t.ClassVar[str] = (
        "In this turn you cannot use:\n{lost}\n"
        "If the task needs one of them, tell the user what you could not check or do, and why. "
        "Never guess it nor leave it unsaid."
    )
    BACKGROUND_LINES: t.ClassVar[int] = 20  # of the end of its output, told with the task

    def __init__(
        self,
        *,
        memory: CoreMemory | None = None,
        sandbox: SandboxCore | None = None,  # already bound to the user
        mcp: MCPClientManager | None = None,
        a2a: A2AClientManager | None = None,
        host: HostTasks | None = None,
        keeper: AnyClient | None = None,  # the model that keeps the memory; None = the agent's
        policy: PermissionPolicy | None = None,  # the agent's; it says which variables hold a key
        warn_before: int = 3,
        max_repeats: int = 3,
    ) -> None:
        super().__init__(warn_before=warn_before, max_repeats=max_repeats)
        self.memory = memory
        self.sandbox = sandbox
        self.mcp = mcp
        self.a2a = a2a
        self.host = host
        self.keeper = keeper
        self.policy = policy or PermissionPolicy.load()

    async def refresh_memory(self, ctx: RunContext) -> None:
        """Read the memory index again; also called when a session opens."""
        if self.memory is not None:
            ctx.memory_index = await self.memory.index(ctx.user_id)

    async def leaving(
        self,
        ctx: RunContext,
        old: list[Message],
        client: AnyClient,
        middleware: MiddlewareChain | None,
    ) -> None:
        # 1. Only with a memory, and when it is on.
        if self.memory is None:
            return
        if not setting.harness_memory_at_compaction:
            return

        # 2. What the user said that is worth remembering goes to the memory;
        #    a cheap model is enough, and without one the agent's own does it.
        try:
            saved = await self.memory.keep(
                ctx.user_id, old, self.keeper or client, ctx.memory_index or "",
                ctx=ctx, middleware=middleware,
            )
        except StopRun:
            raise
        except Exception:
            logger.exception("The memory could not keep what was leaving")
            return
        if saved:
            logger.info("Kept in the memory at compaction: %s", ", ".join(saved))

    async def after_compact(self, ctx: RunContext, state: LoopState) -> None:
        # The model forgot what it saved: show it the memory as it is now.
        await self.refresh_memory(ctx)

    async def notes(self, ctx: RunContext, state: LoopState) -> list[str]:
        notes = await super().notes(ctx, state)
        # 1. Every kind of task is looked at. None is forgotten yet: a turn
        #    cancelled while someone is asked loses nothing.
        mcp = await self.look_mcp(ctx)
        a2a = await self.look_a2a(ctx)
        bash = await self.look_bash(ctx)
        # 2. What is not connected, once a turn (its first call is number 1). After
        #    the looks: one of them may have found that a key ended.
        if state.iteration <= 1:
            notes += self.connection_notes()
        # 3. No wait from here on: each one that ended is forgotten and its note written.
        #    A call that ended may leave tasks: after bash's, which takes one it did not
        #    look at as lost, and before the MCP ones, which forget it if it ended too.
        notes += self.bash_notes(ctx, state, bash)
        notes += self.host_notes(ctx, state)
        notes += self.mcp_notes(ctx, mcp)
        notes += self.a2a_notes(ctx, a2a)
        return notes

    def connection_notes(self) -> list[str]:
        """The MCP servers and the agents that are not connected, in one note."""
        lost = [
            f"- {kind} {name}: {problem.said}"
            for kind, manager in (("MCP server", self.mcp), ("agent", self.a2a)) if manager is not None
            for name, problem in manager.problems.items()
        ]
        return [self.NOT_CONNECTED.format(lost="\n".join(lost))] if lost else []

    async def look_mcp(self, ctx: RunContext) -> list[tuple[MCPTask, CallToolResult | None]]:
        """The MCP tasks of ``ctx`` that ended; they stay in ``ctx``."""
        if self.mcp is None or not ctx.mcp_tasks:
            return []
        try:
            return await self.mcp.collect_tasks(ctx, keep=True)
        except Exception:
            logger.exception("The MCP tasks could not be read")
            return []

    def mcp_notes(self, ctx: RunContext, ended: list[tuple[MCPTask, CallToolResult | None]]) -> list[str]:
        """Forget each MCP task that ended and return its note: its result, or that it was lost."""
        notes: list[str] = []
        for task, result in ended:
            ctx.mcp_tasks.pop(task.task_id, None)
            if result is None:
                notes.append(self.TASK_LOST.format(tool=task.tool_name) + self.BACKGROUND_AGAIN)
                continue
            texts = [str(getattr(part, "text", "")) for part in result.content]
            text = "\n".join(text for text in texts if text) or "(no text)"
            notes.append(self.TASK_ENDED.format(tool=task.tool_name, result=text))
        return notes

    def host_notes(self, ctx: RunContext, state: LoopState) -> list[str]:
        """Forget each call that ended in this program and return its note: its
        result, stopped by the user, or lost. What a subagent used is this turn's."""
        if self.host is None:
            return []
        notes: list[str] = []
        for call_id, tool in list(ctx.host_tasks.items()):
            status = self.host.state(ctx, call_id)
            if status is TaskStatus.RUNNING:
                continue
            taken = self.host.take(ctx, call_id)
            if taken is None:
                notes.append(self.HOST_LOST.format(tool=tool) + self.BACKGROUND_AGAIN)
                continue
            result, used = taken
            state.usage = state.usage + used
            said = result.result if result.success else f"It failed: {result.error}"
            text = said if isinstance(said, str) else json.dumps(said, ensure_ascii=False, default=str)
            told = self.TASK_STOPPED if status is TaskStatus.STOPPED else self.TASK_ENDED
            notes.append(told.format(tool=tool, result=text))
        return notes

    async def look_a2a(self, ctx: RunContext) -> list[tuple[A2ATask, A2AAnswer | None]]:
        """The tasks of ``ctx`` on other agents that ended or ask something; they stay in ``ctx``."""
        if self.a2a is None or not ctx.a2a_tasks:
            return []
        try:
            return await self.a2a.collect_tasks(ctx, keep=True)
        except Exception:
            logger.exception("The tasks of the remote agents could not be read")
            return []

    def a2a_notes(self, ctx: RunContext, ended: list[tuple[A2ATask, A2AAnswer | None]]) -> list[str]:
        """Forget each of those tasks and return its note: stopped by the user,
        lost, a question, or what it said."""
        notes: list[str] = []
        for task, answer in ended:
            # The stop mark is read now: the user may have stopped it during the looks.
            kept = ctx.a2a_tasks.pop(task.key, None)
            stopped = task.stopped or bool(kept and kept.get("stopped"))
            # A task that ends late never replaces a newer conversation.
            if answer is not None and answer.context_id:
                ctx.a2a_talks.setdefault(task.agent_id, answer.context_id)
            text = answer.text.strip() if answer is not None else ""
            said = A2ATool.FROM.format(id=task.agent_id, text=text or A2ATool.SILENT)
            # Stopped: the user asked, and the agent cancelled it or no longer has it.
            if stopped and (answer is None or answer.state is A2AState.CANCELLED):
                notes.append(self.TASK_STOPPED.format(tool=task.tool_name, result=said))
            elif answer is None:
                notes.append(self.TASK_LOST.format(tool=task.tool_name))
            elif answer.state is A2AState.INPUT_REQUIRED:
                asks = A2ATool.ASKS.format(id=task.task_id, question=said)
                notes.append(self.AGENT_ASKS.format(tool=task.tool_name, asks=asks))
            else:
                result = f"({answer.state.value}) {said}"
                notes.append(self.TASK_ENDED.format(tool=task.tool_name, result=result))
        return notes

    async def look_bash(self, ctx: RunContext) -> dict[str, TaskState] | None:
        """How the sandbox has the background tasks of ``ctx``, by id; None
        when there is nothing to ask or it could not be read."""
        if self.sandbox is None or not ctx.tasks or not ctx.session_id:
            return None
        try:
            found = await self.sandbox.tasks(ctx.session_id, lines=self.BACKGROUND_LINES)
        except Exception:
            logger.exception("The background tasks could not be read")
            return None
        return {task.id: task for task in found}

    def bash_notes(self, ctx: RunContext, state: LoopState, known: dict[str, TaskState] | None) -> list[str]:
        """Forget each background task that ended and return its note. One
        that still runs is said once a turn."""
        if known is None or self.sandbox is None:
            return []
        notes: list[str] = []
        for task_id, command in list(ctx.tasks.items()):
            task = known.get(task_id)
            if task is not None and task.state is TaskStatus.RUNNING:
                # Said on the first model call of a turn, already counted as 1: the user is
                # back and it is not over.
                if state.iteration <= 1:
                    text = self.BACKGROUND_SLEPT if self.sandbox.freeze else self.BACKGROUND_RUNNING
                    notes.append(text.format(id=task_id, command=command))
                continue
            del ctx.tasks[task_id]
            if task is None:
                notes.append(self.BACKGROUND_GONE.format(id=task_id, command=command) + self.BACKGROUND_AGAIN)
                continue
            # What it printed goes to the model without the keys the sandbox gave it.
            output = self.policy.hide(task.output, self.sandbox.environment())
            note = self.BACKGROUND_ENDED.format(
                state=TaskOutputTool.state(task), command=command,
                output=output or "(it printed nothing)",
            )
            # Cut, lost or failed: the user decides whether it runs again.
            if task.state in (TaskStatus.CAP, TaskStatus.LOST) or task.code:
                note += self.BACKGROUND_AGAIN
            notes.append(note)
        return notes
