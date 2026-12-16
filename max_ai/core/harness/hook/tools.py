"""Around each tool: who decides whether a call runs."""

import logging
import typing as t

from ....base.tools import CoreTool, ToolContext
from ....config import setting
from ....types.permission import PermissionMode
from ....types.run_context import RunContext
from ....types.tool_call import ToolCallRecord
from ...messages import HARNESS_SOURCE, UserMessage
from ...tool.hook import ToolHook
from ..permission import Action, AgentPolicy, Judge, Permissions, Source

logger = logging.getLogger(__name__)

MIN_RESULT_CHARS = 1_000  # never less, whatever the share and the window
CHARS_PER_TOKEN = 3  # measured: 2.2 (terminal, JSON) to 4.2 (prose, code)


class HarnessToolHook(ToolHook):
    """Around each tool: the rules decide the permission; a call without a rule
    that would ask goes to the judge when there is one."""

    # What the model reads of a call the rules deny.
    DENIED: t.ClassVar[str] = (
        "This call was denied and nothing ran. Reason: {reason}. Do not repeat it or "
        "write it another way to get around this. Go on without it, or tell the user "
        "what you could not do."
    )

    def __init__(
        self,
        *,
        agent: str = "",
        policy: AgentPolicy | None = None,  # the agent's; without one, the harness's own and no user rules
        skills: list[str] | None = None,  # the folders of the skills whose scripts are trusted
        judge: Judge | None = None,  # as given; without one, what the settings ask for
        isolated: bool = False,  # the sandbox keeps a command away from the host's own files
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
        self.isolated = isolated

    @property
    def mode(self) -> PermissionMode:
        """Read at each call: a mode changed while the turn runs is followed from its next tool call."""
        return self.policy.mode

    async def permission(
        self, tool: CoreTool, record: ToolCallRecord, tool_ctx: ToolContext
    ) -> bool | None:
        always = self.mode is PermissionMode.ALWAYS_APPROVE
        # 1. What the rules deny never runs, in any mode.
        verdict = self.permissions.decide(record.tool_name, record.parameters)
        if verdict.action is Action.DENY:
            record.approval_reason = self.DENIED.format(reason=verdict.reason)  # said to the model
            return False
        # 2. What the rules ask. In always-approve the user's own ask is not asked, and
        #    what the harness calls dangerous runs only where the sandbox isolates; a
        #    call that names the settings or a file of keys is asked in every mode.
        if verdict.action is Action.ASK:
            guarded = self.permissions.guarded(Permissions.target(record.parameters))
            if always and not guarded and (verdict.source is Source.USER or self.isolated):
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
        # 5. auto. What "always" may not keep (an interpreter, a wrapper, a loop)
        #    runs code the judge cannot see: it is asked.
        if not self.permissions.can_be_kept(record.tool_name, record.parameters):
            return None
        # 6. The judge may take the question away, never add one.
        safe = await self.judge.safe(
            self.last_request(tool_ctx.run_context), record.tool_name, tool.description, record.parameters
        )
        record.approval_reason = self.judge.note(safe)
        logger.info("%s: %s", record.approval_reason, record.id)
        return True if self.judge.passes(safe) else None

    @staticmethod
    def last_request(ctx: RunContext) -> str:
        """The last thing the user wrote, not what the harness told the model."""
        for message in reversed(ctx.messages):
            if isinstance(message, UserMessage) and message.source != HARNESS_SOURCE:
                return message.text()
        return ""
