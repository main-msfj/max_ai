"""Around each tool: who decides whether a call runs."""

import logging

from ....base.tools import CoreTool, ToolContext
from ....config import setting
from ....types.run_context import RunContext
from ....types.tool_call import ToolCallRecord
from ...messages import HARNESS_SOURCE, UserMessage
from ...tool.hook import ToolHook
from ..permission import Action, Judge, Permissions

logger = logging.getLogger(__name__)


class HarnessToolHook(ToolHook):
    """Around each tool: the rules decide the permission; a call without a rule
    that would ask goes to the judge when there is one."""

    def __init__(
        self,
        *,
        agent: str = "",
        permissions: Permissions | None = None,  # the user's rules, read from setting.json
        judge: Judge | None = None,  # as given; without one, what the settings ask for
    ) -> None:
        self.max_result_chars = setting.harness_tool_result_chars
        self.permissions = permissions or Permissions()
        self.judge = judge or Judge.configured()
        self.agent = agent

    async def permission(
        self, tool: CoreTool, record: ToolCallRecord, tool_ctx: ToolContext
    ) -> bool | None:
        # 1. The rules decide first: deny, dangerous, ask and allow end here.
        verdict = self.permissions.decide(record.tool_name, record.parameters)
        if verdict.action is Action.DENY:
            return False
        if verdict.action is Action.ASK:
            record.approval_reason = verdict.reason  # said to the user with the question
            return None
        if verdict.action is Action.ALLOW:
            return True
        # 2. Without a rule, the tool's own approval mode: an auto-approved one runs.
        answer = await super().permission(tool, record, tool_ctx)
        if answer is not None or self.judge is None:
            return answer
        # 3. What "always" may not keep (an interpreter, a wrapper, a loop) runs
        #    code the judge cannot see: it is asked as before.
        if not self.permissions.can_be_kept(record.tool_name, record.parameters):
            return None
        # 4. The call would ask: the judge may take the question away, never add one.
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
