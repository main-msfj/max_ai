"""ToolHook: the four moments of a tool call where the harness has a say."""

from __future__ import annotations

import json
import mimetypes
import re
import typing as t

from ...errors.sandbox import SandboxError
from ...types.tool_call import ApprovedBy, ToolCallRecord, ToolFile, ToolResult
from ...types.tools import ToolApprovalMode
from ..inputs.image import ImagePart

if t.TYPE_CHECKING:
    from ...base.tools import CoreTool, ToolContext

# What the model reads after a result that was too long.
NOT_SHOWN = "[lines {first} to {last} are not shown here]"
SAVED = (
    "[This result has {total} lines. It is saved whole at {path}. "
    'To read a part: read_file("{path}", offset={first}, limit={limit})]'
)
NOT_SAVED = (
    "[This result has {total} lines and was cut because it is too long. The lines not "
    "shown are lost. Tell the user that your answer may have errors because this result "
    "was cut. If you need the lines not shown, run the tool again asking for less.]"
)
MAX_FILE_BYTES = 20 * 1024 * 1024
FILES = "The tool returned {count} file(s):"
NOT_KEPT = "could not be kept, so it cannot be shown"
NOT_SAVED_IMAGE = "not saved in a file"  # the model still gets the image itself


class ToolHook:
    """Inherit and write only the moments you need. As it is, every call
    goes on, a tool runs alone only if it says so, and a result too long
    is shortened."""

    max_result_chars: int = 8_000  # a longer result is saved to a file and shown cut
    max_images: int = 5  # of one result, shown to the model; the rest are only saved
    line_chars: int = 200  # longest line in the saved copy
    read_lines: int = 250  # the limit the note tells the model to read with

    async def before(
        self, tool: CoreTool, record: ToolCallRecord, tool_ctx: ToolContext
    ) -> ToolResult | None:
        """The call is valid and about to go on. Return None to let it, or
        the result the model gets in its place."""
        return None

    async def permission(
        self, tool: CoreTool, record: ToolCallRecord, tool_ctx: ToolContext
    ) -> bool | None:
        """True runs it, False denies it, None asks the user. As it is: what
        the tool's own ``approval_mode`` says."""
        auto = ToolApprovalMode(tool.approval_mode) == ToolApprovalMode.AUTO_APPROVED
        if not auto:
            return None
        record.approved_by = ApprovedBy.TOOL
        return True

    async def after(
        self, tool: CoreTool, record: ToolCallRecord, tool_ctx: ToolContext, result: ToolResult
    ) -> ToolResult:
        """The tool worked. Return the result the model gets."""
        result = await self.keep_files(record, tool_ctx, result)
        return await self.shorten(record, tool_ctx, result)

    async def failed(
        self, tool: CoreTool, record: ToolCallRecord, tool_ctx: ToolContext, result: ToolResult
    ) -> ToolResult:
        """The tool failed. Return the error the model gets."""
        result = await self.keep_files(record, tool_ctx, result)
        return await self.shorten(record, tool_ctx, result)

    async def keep_files(
        self, record: ToolCallRecord, tool_ctx: ToolContext, result: ToolResult
    ) -> ToolResult:
        """Each file the tool returned goes to the sandbox, and the model gets
        where it is. Without a sandbox it gets what the file was. An image
        also goes to the model as an image."""
        if not result.files:
            return result
        lines: list[str] = []
        images: list[ImagePart] = []
        for number, file in enumerate(result.files, 1):
            what = f"{file.mime_type}, {len(file.data) / 1024:,.0f} KB"
            path = None
            if len(file.data) <= MAX_FILE_BYTES:
                extension = mimetypes.guess_extension(file.mime_type) or ".bin"
                path = await _save(file.data, f"{_safe(record.id)}-{number}{extension}", tool_ctx)
            # The model sees it too; of a failed call it gets only the text.
            image = None
            if result.success and len(images) < self.max_images:
                image = await self.image(file)
            if image is not None:
                images.append(image)
            lines.append(f"- {what}: {path or (NOT_SAVED_IMAGE if image else NOT_KEPT)}")
        note = "\n".join([FILES.format(count=len(lines)), *lines])
        text = _as_text(result)
        shown = f"{text}\n\n{note}" if text else note
        return result.model_copy(
            update={"result" if result.success else "error": shown, "files": [], "images": images}
        )

    @staticmethod
    async def image(file: ToolFile) -> ImagePart | None:
        """``file`` as an image that fits; None when it is not one or is damaged."""
        if not file.mime_type.startswith("image/"):
            return None
        try:
            return await ImagePart(data=file.data).fit()
        except ValueError:
            return None

    async def shorten(
        self, record: ToolCallRecord, tool_ctx: ToolContext, result: ToolResult
    ) -> ToolResult:
        """A result too long to show: its first and last lines, each part with its
        line numbers, and all of it saved in the sandbox when there is one."""
        text = _as_text(result)
        if len(text) <= self.max_result_chars:
            return result

        # 1. The lines as the copy will have them: none longer than the width.
        lines = self.lines(text, self.line_chars)

        # 2. The whole lines that fit from each end, half the room for each.
        head = self.fit(lines, self.max_result_chars // 2)
        tail = self.fit(lines[head:][::-1], self.max_result_chars // 2)
        field = "result" if result.success else "error"
        if head + tail >= len(lines):
            # Nothing would be hidden: the lines as they are now, which fit.
            return result.model_copy(update={field: "\n".join(lines)})

        # 3. The copy, so read_file finds the same line numbers the model is told.
        path = await _save("\n".join(lines).encode(), f"{_safe(record.id)}.txt", tool_ctx)
        total, last = len(lines), len(lines) - tail
        if path is not None:
            note = SAVED.format(total=total, path=path, first=head + 1, limit=self.read_lines)
        else:
            note = NOT_SAVED.format(total=total)

        # 4. What the model reads: every part says which lines it is.
        shown = "\n".join([
            f"[lines 1 to {head}]", *lines[:head], "",
            NOT_SHOWN.format(first=head + 1, last=last), "",
            f"[lines {last + 1} to {total}]", *lines[last:], "",
            note,
        ])
        return result.model_copy(update={field: shown})

    @staticmethod
    def lines(text: str, width: int) -> list[str]:
        """``text`` as lines no longer than ``width``: JSON is indented, any other
        long line is split."""
        lines = text.splitlines()
        if all(len(line) <= width for line in lines):
            return lines
        try:
            lines = json.dumps(json.loads(text), indent=2, ensure_ascii=False).splitlines()
        except (ValueError, RecursionError):
            pass  # not JSON, or nested too deep to read: its long lines are split as they are
        return [line[at:at + width] for line in lines for at in range(0, len(line), width) or [0]]

    @staticmethod
    def fit(lines: t.Sequence[str], room: int) -> int:
        """How many of the first ``lines`` fit whole in ``room`` characters; at least one."""
        used = 0
        for count, line in enumerate(lines):
            used += len(line) + 1
            if used > room and count:
                return count
        return len(lines)


def _as_text(result: ToolResult) -> str:
    """What the model would read of ``result``."""
    if not result.success:
        return result.error or ""
    if isinstance(result.result, str):
        return result.result
    return json.dumps(result.result, ensure_ascii=False, default=str)


def _safe(call_id: str) -> str:
    """A call id as a file name: it comes from the model's provider."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", call_id)


async def _save(data: bytes, name: str, tool_ctx: ToolContext) -> str | None:
    """Where ``data`` was saved in the session's tmp; None when it could not be."""
    if tool_ctx.sandbox is None or not tool_ctx.session_id:
        return None
    try:
        return await tool_ctx.sandbox.upload_file(
            tool_ctx.session_id, f"tool_results/{name}", data, temporary=True
        )
    except (SandboxError, ValueError):
        return None  # saving failed: the caller says so instead
