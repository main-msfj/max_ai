"""Around each tool: who decides whether a call runs."""

import json
import logging
import typing as t
from datetime import datetime, timezone

from ....base.tools import CoreTool, ToolContext
from ....config import setting
from ....errors.sandbox import SandboxError
from ....types.permission import PermissionMode
from ....types.run_context import RunContext
from ....types.tool_call import ApprovedBy, JudgeCall, ToolCallRecord, ToolResult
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
        request: str | None = None,  # what the user asked, for a subagent: its own task is not theirs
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
        self.request = request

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
                record.approved_by = ApprovedBy.MODE
                return True
            record.approval_reason = verdict.reason  # said to the user with the question
            return None
        if verdict.action is Action.ALLOW:
            record.approved_by = ApprovedBy.RULES
            return True
        # 3. Without a rule, the tool's own approval mode: an auto-approved one runs.
        answer = await super().permission(tool, record, tool_ctx)
        if answer is not None:
            return answer
        # 4. The call would ask: always-approve runs it, ask asks it.
        if always:
            record.approved_by = ApprovedBy.MODE
            return True
        if self.mode is PermissionMode.ASK or self.judge is None:
            return None
        # 5. auto. The judge also reads the files the command names: a script is code too.
        files = await self.named_files(record, tool_ctx)
        if files is None:
            record.approval_reason = Judge.UNREAD
            return None
        # 6. The judge reads the call whole and may take the question away, never add one.
        asked = self.last_request(tool_ctx.run_context) if self.request is None else self.request
        call = (asked, record.tool_name, tool.description, record.parameters, files)
        started = datetime.now(timezone.utc)
        answer = await self.judge.safe(*call)
        ended = datetime.now(timezone.utc)
        said = record.approval_reason = self.judge.note(answer.safe, record.parameters)
        logger.info("%s: %s", said, record.id)
        # 7. What it read and said, for the trace; one too long was never sent to it.
        if not self.judge.too_long(record.parameters):
            box, read = tool_ctx.sandbox, self.judge.state(*call)
            record.judged = JudgeCall(
                model=self.judge.model, said=said, safe=answer.safe, usage=answer.usage,
                read=self.permissions.policy.hide(read, box.environment()) if box else read,
                started_at=started, ended_at=ended,
            )
        if not self.judge.passes(answer.safe):
            return None
        record.approved_by = ApprovedBy.JUDGE
        return True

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
        """The text files a bash command names, for the judge. None: a file it runs
        could not be read, or with the call they are more than the judge is given."""
        rules = self.permissions
        target = Permissions.target(record.parameters)
        scripts = rules.scripts(record.tool_name, target)
        # 1. A file the policy protects is never read, whoever names it.
        words = [word for word in rules.words(record.tool_name, target) if not rules.protected(word)]
        # 2. After a cd a relative path is somewhere else: it is not looked for here.
        if rules.moves(record.tool_name, target):
            words = [word for word in words if word.startswith(("/", "~"))]
        # 3. Nowhere to look, or more words than are asked about.
        box = tool_ctx.sandbox
        if box is None or not words:
            return None if scripts else {}
        if len(words) > Permissions.WORDS_MAX:
            return None
        # 4. The sandbox says which words are text files, seen from where bash is.
        cwd = tool_ctx.run_context.cwd or box.session_paths(tool_ctx.session_id)["workspace"]
        room = Judge.MAX_CALL_CHARS - len(Judge.call(record.parameters))
        try:
            found = await box.text_files(words, cwd, max(0, room))
        except SandboxError:
            return None
        if found is None:
            return None
        # 5. A link to a protected file is that file: left out. A file the command
        #    runs that was not read: the user is asked.
        files = {word: text for word, (path, text) in found.items() if not rules.protected(path)}
        return None if any(script not in files for script in scripts) else files

    @staticmethod
    def last_request(ctx: RunContext) -> str:
        """The last thing the user wrote, not what the harness told the model."""
        for message in reversed(ctx.messages):
            if isinstance(message, UserMessage) and message.source != HARNESS_SOURCE:
                return message.text()
        return ""
