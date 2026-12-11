"""read_file: read code, text, a notebook or a PDF from the session's folders."""

from __future__ import annotations

import json
import shlex
import typing as t
from pathlib import Path

from .....base.tools import CoreTool, ToolContext
from .....types.tool_call import ToolCallRecord, ToolResult
from .....types.tools import ToolApprovalMode
from .._seen import FilesSeen

SCRIPT = Path(__file__).with_name("script.py").read_text()  # sent to the sandbox


class ReadFileTool(CoreTool):
    """Reads lines of a file inside the session's workspace, tmp, memory or loaded skills."""

    TOOL_NAME: t.ClassVar[str] = "read_file"
    DESCRIPTION: t.ClassVar[str] = (
        "Read a file: code, text, a Jupyter notebook or a PDF. Returns its lines "
        "with their numbers; use offset and limit to read a long file in parts."
    )
    MAX_LINE_CHARS: t.ClassVar[int] = 2000  # a longer line is cut
    FOOTER_CHARS: t.ClassVar[int] = 100  # room kept for the line that says where to continue
    NUMBER_CHARS: t.ClassVar[int] = 8  # the number, its tab and the end of the line

    sandbox = True  # the files are there, not on the host

    def __init__(self, max_lines: int = 250) -> None:
        self.max_lines = max_lines  # lines one call returns at most
        super().__init__(
            name=self.TOOL_NAME,
            description=self.DESCRIPTION,
            approval_mode=ToolApprovalMode.AUTO_APPROVED,
            read_only=True,
        )

    @property
    def parameters(self) -> dict[str, t.Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The file, relative to your working directory or absolute.",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "First line to read. Default 1.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": f"How many lines to read. Default and maximum {self.max_lines}.",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        }

    async def execute(self, tool_request: ToolCallRecord, tool_ctx: ToolContext) -> ToolResult:
        path = tool_request.parameters["path"]
        first = tool_request.parameters.get("offset", 1)
        limit = min(tool_request.parameters.get("limit", self.max_lines), self.max_lines)

        # 1. Where this session may read: its workspace, its tmp, the memory and
        #    the folders of the skills loaded for this agent, no other skill.
        sandbox = tool_ctx.sandbox
        if sandbox is None:
            return ToolResult.execution_error(tool_request.id, "read_file needs a sandbox.")
        paths = sandbox.session_paths(tool_ctx.session_id)
        start = FilesSeen.start(tool_ctx, paths["workspace"])
        chars = tool_ctx.max_result_chars - self.FOOTER_CHARS
        request = {
            "path": path, "cwd": start, "first": first, "limit": limit,
            "width": min(self.MAX_LINE_CHARS, chars - self.NUMBER_CHARS),
            "chars": chars,
            "allowed": [
                paths["workspace"], paths["tmp"], str(sandbox.layout.memory),
                *(str(sandbox.layout.skills / name) for name in tool_ctx.skills),
            ],
        }

        # 2. The script runs inside the sandbox, where the files and their links are.
        ran = await sandbox.execute_command(
            f"python3 -c {shlex.quote(SCRIPT)} {shlex.quote(json.dumps(request))}"
        )
        if ran.exit_code != 0:
            return ToolResult.execution_error(tool_request.id, f"{path} could not be read.")
        answer = json.loads(ran.stdout)

        # 3. The script explains in words what went wrong.
        if not answer["ok"]:
            return ToolResult.execution_error(tool_request.id, f"{path}: {answer['error']}.")

        # 4. Note what the model saw, so a later write knows the file is known.
        tool_ctx.run_context.files_seen[FilesSeen.key(start, path)] = answer["sha256"]

        # 5. Tell the model when there is more, and where to continue.
        total, last, lines = answer["total"], answer["last"], answer["lines"]
        if not lines:
            return ToolResult.success_result(tool_request.id, f"{path} has {total} lines.")
        if last < total:
            lines += f"\n[lines {first}-{last} of {total}; continue with offset={last + 1}]"
        return ToolResult.success_result(tool_request.id, lines)
