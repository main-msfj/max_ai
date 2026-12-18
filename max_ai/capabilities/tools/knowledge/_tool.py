"""search_knowledge: one tool for every knowledge source of the agent."""

from __future__ import annotations

import logging
import typing as t

from ....base.knowledge import CoreKnowledge
from ....base.tools import CoreTool, ToolContext
from ....errors.knowledge import KnowledgeError
from ....types.tool_call import ToolCallRecord, ToolResult
from ....types.tools import ToolApprovalMode

logger = logging.getLogger(__name__)


class SearchKnowledgeTool(CoreTool):
    """The model names a source and gives a query; how it is searched is the
    source's own. It only reads, so several searches run at once."""

    DESCRIPTION: t.ClassVar[str] = (
        "Search one of your knowledge sources for texts that answer a question. Use it when the "
        "answer depends on what these sources hold, before answering from what you remember. "
        "Sources:\n{sources}"
    )
    NOTHING: t.ClassVar[str] = "Nothing in {name} matches that query. Try other words, or another source."
    UNKNOWN: t.ClassVar[str] = "There is no knowledge source named {name!r}. The sources are: {names}."
    FAILED: t.ClassVar[str] = "{name} could not be searched right now. Answer without it, and say that you could not search it."

    def __init__(self, sources: t.Sequence[CoreKnowledge]) -> None:
        self.sources = {source.name: source for source in sources}
        if len(self.sources) != len(sources):
            raise KnowledgeError("two knowledge sources have the same name: the model picks one by its name")
        listed = "\n".join(f"- {source.name}: {source.description}" for source in sources)
        super().__init__(
            name=CoreKnowledge.SEARCH_TOOL, description=self.DESCRIPTION.format(sources=listed),
            approval_mode=ToolApprovalMode.AUTO_APPROVED, read_only=True,
        )

    @property
    def parameters(self) -> dict[str, t.Any]:
        return {
            "type": "object",
            "properties": {
                "knowledge": {"type": "string", "enum": list(self.sources), "description": "The source to search."},
                "query": {
                    "type": "string",
                    "description": "What you are looking for, in the user's own words when you can.",
                },
            },
            "required": ["knowledge", "query"],
            "additionalProperties": False,
        }

    async def execute(self, tool_request: ToolCallRecord, tool_ctx: ToolContext) -> ToolResult:
        name: str = tool_request.parameters["knowledge"]
        # 1. A name the model made up: it is told the real ones.
        source = self.sources.get(name)
        if source is None:
            return ToolResult.execution_error(
                tool_request.id, self.UNKNOWN.format(name=name, names=", ".join(self.sources))
            )
        # 2. Why a search failed stays in the log: the model only hears that it did.
        try:
            blocks = await source.search(tool_request.parameters["query"])
        except Exception:  # noqa: BLE001 — a source that fails never ends the turn
            logger.warning("Knowledge %s could not be searched", name, exc_info=True)
            return ToolResult.execution_error(tool_request.id, self.FAILED.format(name=name))
        if not blocks:
            return ToolResult.success_result(tool_request.id, self.NOTHING.format(name=name))
        # 3. Where it comes from first: if the text is cut, the model can still say where it is.
        found = [{"metadata": block.metadata, "content": block.content} for block in blocks]
        return ToolResult.success_result(tool_request.id, found)
