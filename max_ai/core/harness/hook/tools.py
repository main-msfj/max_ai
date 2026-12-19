"""Around each tool: who decides whether a call runs."""

import json
import logging
import typing as t

from ....base.tools import CoreTool, ToolContext
from ....config import setting
from ....errors.sandbox import SandboxError
from ....types.permission import PermissionMode
from ....types.run_context import RunContext
from ....types.tool_call import ToolCallRecord, ToolResult
from ...messages import HARNESS_SOURCE, UserMessage
from ...tool.hook import ToolHook
from ..permission import Action, AgentPolicy, Judge, Permissions

logger = logging.getLogger(__name__)

MIN_RESULT_CHARS = 1_000  # never less, whatever the share and the window
CHARS_PER_TOKEN = 3  # measured: 2.2 (terminal, JSON) to 4.2 (prose, code)


class HarnessToolHook(ToolHook):
    """Around each tool: the policy and the user's rules decide the permission;
    a call without a rule that would ask goes to the judge when there is one."""

    # What the model reads of a call the policy or the user's rules deny.
    DENIED: t.ClassVar[str] = (
        "This call was denied and nothing ran. Reason: {reason}. Do not repeat it and do "
        "not write the same thing another way to get around this. Do the task in a way "
        "that does not need it, or tell the user what you could not do."
    )

    def __init__(
        self,
        *,
        agent: str = "",
        policy: AgentPolicy | None = None,  # the agent's; without one, the harness's own and no user rules
        skills: list[str] | None = None,  # the folders of the skills whose scripts are trusted
        judge: Judge | None = None,  # as given; without one, what the settings ask for
        context_window: int = 128_000,  # of the model, in tokens
    ) -> None:
        self.max_result_chars = max(
            MIN_RESULT_CHARS, int(setting.harness_tool_result_share * context_window * CHARS_PER_TOKEN)
        )
        self.line_chars = setting.harness_tool_result_line_chars
        self.read_lines = setting.harness_read_file_lines
        self.policy = policy or AgentPolicy()
        self.permissions = Permissions(self.policy.policy, self.policy.permission, skills)
        self.judge = judge or Judge.configured()
        self.agent = agent

    @property
    def mode(self) -> PermissionMode:
        """Read at each call: a mode changed while the turn runs is followed from its next tool call."""
        return self.policy.mode

    async def permission(
        self, tool: CoreTool, record: ToolCallRecord, tool_ctx: ToolContext
    ) -> bool | None:
        always = self.mode is PermissionMode.ALWAYS_APPROVE
        # 1. What the policy or the user's rules deny never runs, in any mode.
        verdict = self.permissions.decide(record.tool_name, record.parameters)
        if verdict.action is Action.DENY:
            record.approval_reason = self.DENIED.format(reason=verdict.reason)  # said to the model
            return False
        # 2. What the user's own rules ask: asked, but not in always-approve.
        if verdict.action is Action.ASK:
            if always:
                return True
            record.approval_reason = verdict.reason  # said to the user with the question
            return None
        if verdict.action is Action.ALLOW:
            return True
        # 3. Without a rule, the tool's own approval mode: an auto-approved one runs.
        answer = await super().permission(tool, record, tool_ctx)
        if answer is not None:
            return answer
        # 4. The call would ask: always-approve runs it, ask asks it.
        if always:
            return True
        if self.mode is PermissionMode.ASK or self.judge is None:
            return None
        # 5. auto. The judge also reads the files the command names: a script is code too.
        files = await self.named_files(record, tool_ctx)
        if files is None:
            record.approval_reason = Judge.UNREAD
            return None
        # 6. The judge reads the call whole and may take the question away, never add one.
        safe = await self.judge.safe(
            self.last_request(tool_ctx.run_context), record.tool_name, tool.description, record.parameters, files
        )
        record.approval_reason = self.judge.note(safe, record.parameters)
        logger.info("%s: %s", record.approval_reason, record.id)
        return True if self.judge.passes(safe) else None

    async def after(
        self, tool: CoreTool, record: ToolCallRecord, tool_ctx: ToolContext, result: ToolResult
    ) -> ToolResult:
        # Before it is cut or saved: the copy in the sandbox has no key either.
        return await super().after(tool, record, tool_ctx, self.hide(result, tool_ctx))

    async def failed(
        self, tool: CoreTool, record: ToolCallRecord, tool_ctx: ToolContext, result: ToolResult
    ) -> ToolResult:
        return await super().failed(tool, record, tool_ctx, self.hide(result, tool_ctx))

    def hide(self, result: ToolResult, tool_ctx: ToolContext) -> ToolResult:
        """``result`` without the values of the keys the sandbox gives its commands."""
        box = tool_ctx.sandbox
        field = "result" if result.success else "error"
        value: t.Any = getattr(result, field)
        if box is None or value is None:
            return result
        # A result with no key in it stays as the tool gave it, text or not.
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        hidden = self.permissions.policy.hide(text, box.environment())
        return result if hidden == text else result.model_copy(update={field: hidden})

    async def named_files(self, record: ToolCallRecord, tool_ctx: ToolContext) -> dict[str, str] | None:
        """The text files a bash command names, for the judge. None: a script it runs
        was not found, or with the command they are more than the judge is given."""
        target = Permissions.target(record.parameters)
        words = self.permissions.words(record.tool_name, target)
        scripts = self.permissions.scripts(record.tool_name, target)
        # 1. Nothing to look for, or nowhere to look.
        box = tool_ctx.sandbox
        if box is None or not words:
            return None if scripts else {}
        # 2. The sandbox says which words are text files, seen from where bash is.
        cwd = tool_ctx.run_context.cwd or box.session_paths(tool_ctx.session_id)["workspace"]
        try:
            files = await box.text_files(words, cwd, max(0, Judge.MAX_CALL_CHARS - len(target)))
        except SandboxError:
            return None
        # 3. Too much, or a script that was not found: the user is asked.
        if files is None or any(script not in files for script in scripts):
            return None
        return files

    @staticmethod
    def last_request(ctx: RunContext) -> str:
        """The last thing the user wrote, not what the harness told the model."""
        for message in reversed(ctx.messages):
            if isinstance(message, UserMessage) and message.source != HARNESS_SOURCE:
                return message.text()
        return ""
