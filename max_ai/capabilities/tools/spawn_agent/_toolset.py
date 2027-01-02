"""spawn_agent: the agent gives one task to a subagent and waits for its answer."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import typing as t

from pydantic import BaseModel

from ....base.tools import CoreTool, ToolContext
from ....config import setting
from ....core.event_type import (
    CoreEvent,
    ModelResponseEvent,
    SubagentEvent,
    ToolCallEvent,
    ToolCallResponseEvent,
)
from ....types.tool_call import FailureReason, ToolCallRecord, ToolResult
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
    FULL: t.ClassVar[str] = "full"  # the user has too many working: this one did not start
    TOO_MANY: t.ClassVar[str] = (
        "This subagent did not start: {most} already work for this user. You are told when one "
        "ends; start this one then, or do its task yourself."
    )
    STOPPED_BY_USER: t.ClassVar[str] = (
        "The user stopped this subagent. Do not start it again. Go on with what the "
        "others found, and say in your answer that this part was not done."
    )
    NOT_HERE: t.ClassVar[str] = "A subagent cannot start subagents. Do the task yourself."
    NOT_FINISHED: t.ClassVar[str] = "The subagent did not finish ({reason})."
    CUT: t.ClassVar[str] = "The subagent was cut at its timeout of {seconds:g} seconds."
    LAST_STEPS: t.ClassVar[int] = 20  # the calls told of a subagent that ended early
    CALL_CHARS: t.ClassVar[int] = 150  # of each call's parameters
    WORDS_CHARS: t.ClassVar[int] = 2_000  # of its last words
    FAILED: t.ClassVar[str] = (
        "The subagent failed. Do what is left yourself, or try once more; do not repeat what it did."
    )

    def __init__(self) -> None:
        super().__init__(
            name=self.TOOL_NAME, description=self.DESCRIPTION,
            approval_mode=ToolApprovalMode.AUTO_APPROVED,
        )
        self.timeout = setting.harness_subagent_seconds  # the subagent whole, not one of its tools
        self.parallel = setting.harness_parallel_subagents
        self.background_after = math.inf  # it goes on by itself only when the user writes or asks

    def label(self, record: ToolCallRecord) -> str:
        title = " ".join(str(record.parameters.get("description", "")).split())  # one line
        return f"{self.name} ({title})"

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
        #    Its calls and last words are kept: if it ends early, the parent is told them.
        steps: dict[str, tuple[str, str]] = {}  # call id: what it was, how it ended
        words = ""

        def tell(event: CoreEvent) -> None:
            nonlocal words
            if isinstance(event, ToolCallEvent):
                steps[event.tool_call_id] = (self._call(event), "not finished")
            elif isinstance(event, ToolCallResponseEvent) and event.tool_call_id in steps:
                done = event.tool_result is not None and event.tool_result.success
                steps[event.tool_call_id] = (steps[event.tool_call_id][0], "ok" if done else "failed")
            elif isinstance(event, ModelResponseEvent) and event.response:
                words = event.response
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
            cut = self.CUT.format(seconds=self.timeout)
            return ToolResult.tool_failure(
                tool_request.id, f"{cut}\n{self._did(steps, words)}", FailureReason.TIMEOUT
            )
        except Exception:  # noqa: BLE001 — a subagent that fails never ends the parent's turn
            logger.warning("A subagent failed", exc_info=True)
            return ToolResult.execution_error(tool_request.id, f"{self.FAILED}\n{self._did(steps, words)}")
        if reason == self.FULL:
            return ToolResult.execution_error(tool_request.id, self.TOO_MANY.format(most=self.parallel))
        # 4. Its last message is the result; an early end is said as an error, with what it did.
        if reason == self.DONE:
            return ToolResult.success_result(tool_request.id, text)
        end = self.STOPPED_BY_USER if reason == self.STOPPED else self.NOT_FINISHED.format(reason=reason)
        return ToolResult.execution_error(tool_request.id, f"{end}\n{self._did(steps, text or words)}")

    @classmethod
    def _call(cls, event: ToolCallEvent) -> str:
        """One call in one short line: the tool and its parameters."""
        text = json.dumps(event.parameters, ensure_ascii=False, default=str)
        return f"{event.tool_name} {text[:cls.CALL_CHARS]}{'…' if len(text) > cls.CALL_CHARS else ''}"

    @classmethod
    def _did(cls, steps: dict[str, tuple[str, str]], words: str) -> str:
        """What a subagent that ended early had done: its last calls and its last words."""
        if not steps and not words:
            return "It had done nothing yet."
        shown = list(steps.values())[-cls.LAST_STEPS:]
        lines = [f"Before that it made {len(steps)} tool calls; the last {len(shown)}:"] if steps else []
        lines += [f"- {call} -> {end}" for call, end in shown]
        if words:
            lines.append(f"Its last words: {words[-cls.WORDS_CHARS:]}")
        return "\n".join(lines)
