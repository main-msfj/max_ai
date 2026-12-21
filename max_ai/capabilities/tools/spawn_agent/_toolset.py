"""spawn_agent: the agent gives one task to a subagent and waits for its answer."""

from __future__ import annotations

import asyncio
import logging
import typing as t

from pydantic import BaseModel

from ....base.tools import CoreTool, ToolContext
from ....config import setting
from ....core.event_type import CoreEvent, SubagentEvent
from ....types.tool_call import ToolCallRecord, ToolResult
from ....types.tools import ToolApprovalMode

logger = logging.getLogger(__name__)


class SpawnAgentToolConfig(BaseModel):
    """spawn_agent has no settings: stored empty, so an agent that has it can be stored."""


class SpawnAgentTool(CoreTool):
    """Start a subagent of the agent for one task and wait for its answer.

    The subagent is the same agent with an empty conversation; the agent
    starts it (``tool_ctx.spawn``). A subagent never starts subagents."""

    component_schema = SpawnAgentToolConfig
    component_provider_override = "max_ai.capabilities.tools.spawn_agent.SpawnAgentTool"

    TOOL_NAME: t.ClassVar[str] = "spawn_agent"
    DESCRIPTION: t.ClassVar[str] = (
        "Give one task to a subagent: a copy of you with the same tools and an empty "
        "conversation. It works alone and returns one final answer. Use it for work of "
        "many steps whose details you do not need, such as a long search. Subagents started "
        "in the same reply work at once: give each a part that does not depend on the "
        "others, and never the same file to change."
    )
    TASK: t.ClassVar[str] = (
        "You are a subagent the main agent started for one task. Your last message is the "
        "only thing it reads: put in it everything it needs. Nobody can answer questions "
        "or approve calls for you: if something is missing or denied, do not guess; say it "
        "in your answer.\n\nTask:\n{task}"
    )
    DONE: t.ClassVar[str] = "stop"  # the finish reason of a subagent that answered
    STOPPED: t.ClassVar[str] = "stopped"  # the finish reason of a subagent the user stopped
    STOPPED_BY_USER: t.ClassVar[str] = (
        "The user stopped this subagent. Do not start it again. Go on with what the "
        "others found, and say in your answer that this part was not done."
    )
    NOT_HERE: t.ClassVar[str] = "A subagent cannot start subagents. Do the task yourself."
    NOT_FINISHED: t.ClassVar[str] = "The subagent did not finish ({reason}).\n{text}"
    FAILED: t.ClassVar[str] = "The subagent failed. Do the task yourself, or try once more."

    def __init__(self) -> None:
        super().__init__(
            name=self.TOOL_NAME, description=self.DESCRIPTION,
            approval_mode=ToolApprovalMode.AUTO_APPROVED,
        )
        self.timeout = setting.harness_subagent_seconds  # the subagent whole, not one of its tools
        self.parallel = setting.harness_parallel_subagents

    def _to_config(self) -> SpawnAgentToolConfig:
        return SpawnAgentToolConfig()

    @classmethod
    def _from_config(cls, config: BaseModel) -> t.Self:
        return cls()

    @property
    def parameters(self) -> dict[str, t.Any]:
        return {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string", "minLength": 1,
                    "description": "What this subagent does, in 3 to 5 words. It is shown to the user.",
                },
                "task": {
                    "type": "string", "minLength": 1,
                    "description": "What to do and what to return. The subagent knows only what you write here.",
                },
            },
            "required": ["description", "task"],
            "additionalProperties": False,
        }

    async def execute(self, tool_request: ToolCallRecord, tool_ctx: ToolContext) -> ToolResult:
        # 1. Only a parent's turn has how to start one.
        if tool_ctx.spawn is None:
            return ToolResult.execution_error(tool_request.id, self.NOT_HERE)

        # 2. What the subagent does is told outside under this call, never as the parent's own.
        def tell(event: CoreEvent) -> None:
            if tool_ctx.emit_event is not None:
                tool_ctx.emit_event(
                    SubagentEvent(source=self.name, tool_call_id=tool_request.id, event=event)
                )

        # 3. The subagent works; what breaks in it is this call's error, never the turn's.
        task = self.TASK.format(task=tool_request.parameters["task"])
        try:
            # Its own limit, exact: the dispatcher's is only the net, 30 s later.
            reason, text = await asyncio.wait_for(tool_ctx.spawn(tool_request.id, task, tell), self.timeout)
        except asyncio.TimeoutError:
            return ToolResult.timeout(tool_request.id, self.timeout)
        except Exception:  # noqa: BLE001 — a subagent that fails never ends the parent's turn
            logger.warning("A subagent failed", exc_info=True)
            return ToolResult.execution_error(tool_request.id, self.FAILED)
        # 4. Its last message is the result; an early end is said as an error.
        if reason == self.STOPPED:
            return ToolResult.execution_error(tool_request.id, self.STOPPED_BY_USER)
        if reason != self.DONE:
            return ToolResult.execution_error(
                tool_request.id, self.NOT_FINISHED.format(reason=reason, text=text)
            )
        return ToolResult.success_result(tool_request.id, text)
