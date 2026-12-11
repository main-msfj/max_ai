"""read_memory, update_memory and delete_memory: the model's own facts, on the host."""

from __future__ import annotations

import typing as t

from ....base.memory import CoreMemory, Fact
from ....base.tools import CoreTool, ToolContext
from ....types.tool_call import ToolCallRecord, ToolResult
from ....types.tools import ToolApprovalMode


class MemoryTool(CoreTool):
    """What the three memory tools share: they run on the host, on the
    memory of the user of the conversation. Only removing a fact asks first."""

    TOOL_NAME: t.ClassVar[str]
    DESCRIPTION: t.ClassVar[str]
    FIELDS: t.ClassVar[dict[str, str]]  # each parameter and what it is; all are text
    READ_ONLY: t.ClassVar[bool] = False
    APPROVAL: t.ClassVar[ToolApprovalMode] = ToolApprovalMode.AUTO_APPROVED
    MISSING: t.ClassVar[str] = "There is no fact named {name!r}. The names are in the list of your memory."

    def __init__(self, memory: CoreMemory) -> None:
        self.memory = memory
        super().__init__(
            name=self.TOOL_NAME, description=self.DESCRIPTION,
            approval_mode=self.APPROVAL, read_only=self.READ_ONLY,
        )

    @property
    def parameters(self) -> dict[str, t.Any]:
        return {
            "type": "object",
            "properties": {
                name: {"type": "string", "description": text} for name, text in self.FIELDS.items()
            },
            "required": list(self.FIELDS),
            "additionalProperties": False,
        }


class ReadMemoryTool(MemoryTool):
    """read_memory: one fact whole."""

    TOOL_NAME = CoreMemory.READ_TOOL
    DESCRIPTION = "Read one fact of your memory whole: its type, its description and its content."
    FIELDS = {"name": "The name of the fact, as the list of your memory shows it."}
    READ_ONLY = True

    async def execute(self, tool_request: ToolCallRecord, tool_ctx: ToolContext) -> ToolResult:
        name: str = tool_request.parameters["name"]
        try:
            fact = await self.memory.read(tool_ctx.user_id, name)
        except ValueError as error:
            return ToolResult.execution_error(tool_request.id, str(error))
        if fact is None:
            return ToolResult.execution_error(tool_request.id, self.MISSING.format(name=name))
        return ToolResult.success_result(tool_request.id, self.memory.text(fact))


class UpdateMemoryTool(MemoryTool):
    """update_memory: a fact saved whole, new or in place of the one with its name."""

    TOOL_NAME = CoreMemory.UPDATE_TOOL
    DESCRIPTION = (
        "Save one fact in your memory. Always send the whole fact: with a name that is "
        "already in your memory it replaces that fact, with a new name it adds one."
    )
    FIELDS = {
        "name": "A short name with hyphens, such as prefers-uv.",
        "type": "One word for the kind of fact, such as user, feedback, project or reference.",
        "description": "The fact in one line: all you see of it in later conversations.",
        "content": "The fact with its details, and the why when it has one.",
    }

    TOO_LONG: t.ClassVar[str] = (
        "Not saved: the fact has {size} characters and only {room} can be read back "
        "whole. Make it shorter, or split it into smaller facts."
    )

    async def execute(self, tool_request: ToolCallRecord, tool_ctx: ToolContext) -> ToolResult:
        fact = Fact(**tool_request.parameters)
        # 1. What read_memory could not show whole is not saved: the next change
        #    of the fact would start from a cut text.
        size, room = len(self.memory.text(fact)), tool_ctx.max_result_chars
        if size > room:
            return ToolResult.execution_error(
                tool_request.id, self.TOO_LONG.format(size=size, room=room)
            )
        # 2. Checked and saved whole, in place of the one with its name.
        try:
            fact = await self.memory.update(tool_ctx.user_id, fact)
        except ValueError as error:
            return ToolResult.execution_error(tool_request.id, f"Not saved: {error}.")
        return ToolResult.success_result(tool_request.id, f"Saved {fact.name}.")


class DeleteMemoryTool(MemoryTool):
    """delete_memory: a fact that is no longer true leaves the memory."""

    TOOL_NAME = CoreMemory.DELETE_TOOL
    DESCRIPTION = "Remove one fact from your memory, when it is no longer true."
    FIELDS = {"name": "The name of the fact, as the list of your memory shows it."}
    APPROVAL = ToolApprovalMode.ASK_APPROVED  # a fact is never lost without the user

    async def execute(self, tool_request: ToolCallRecord, tool_ctx: ToolContext) -> ToolResult:
        name: str = tool_request.parameters["name"]
        try:
            deleted = await self.memory.delete(tool_ctx.user_id, name)
        except ValueError as error:
            return ToolResult.execution_error(tool_request.id, str(error))
        if not deleted:
            return ToolResult.execution_error(tool_request.id, self.MISSING.format(name=name))
        return ToolResult.success_result(tool_request.id, f"Deleted {name}.")
