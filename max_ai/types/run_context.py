"""
Run Context Management

This Module works a parent for agent running context
this is the value that change in running time
"""
from __future__ import annotations

from pydantic import BaseModel, Field, JsonValue

from ..capabilities.tools.plan import AgentPlan
from ..core.compaction import CompactionState
from ..core.ids import short_id
from ..core.messages import Message, MessageContent
from ..core.tool.state import ToolState
from .context import Context
from .summary import Summary
from .todos import Todo


# -------- RUNNING CONTEXT -----------------------------------------------------------
class RunContext(BaseModel):
    """Run Context State"""

    user_id: str = Field(default="user_001")
    session_id: str | None = Field(default=None)
    run_id: str = Field(default_factory=short_id)
    source_id: str | None = None  # the run_id of the agent that called this one over A2A
    messages: list[Message] = Field(default_factory=list) # type: ignore
    window_from: int = 0  # place in the whole conversation of the first message here
    tool_state: ToolState = Field(default_factory=ToolState)
    plan: AgentPlan | None = Field(default=None)
    compaction: CompactionState = Field(default_factory=CompactionState)
    completion_state: dict[str, dict[str, JsonValue]] = Field(
        default_factory=dict,
        description=(
            "Per-gate evidence, keyed by CompletionBase.gate_id. Turn-scoped: "
            "reset when a new task starts, preserved across pause/resume."
        ),
    )
    middleware_state: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)  # each middleware's own state, by class name
    mcp_tasks: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)  # MCP tasks still running, by task id
    a2a_tasks: dict[str, dict[str, JsonValue]] = Field(default_factory=dict)  # tasks other agents still run, by task id
    host_tasks: dict[str, str] = Field(default_factory=dict)  # calls that go on in the program: call id -> tool
    a2a_talks: dict[str, str] = Field(default_factory=dict)  # by remote agent: its conversation (context_id)
    tasks: dict[str, str] = Field(default_factory=dict)  # background tasks still running: id -> command
    cwd: str | None = None  # where bash ended, when not the workspace
    files_seen: dict[str, str] = Field(default_factory=dict)  # file path -> sha256 the model saw
    todos: list[Todo] = Field(default_factory=list)  # the agent's list of things to do
    context: Context | None = None  # the model's window, part by part, in the last call
    summary: Summary | None = None  # what is kept of the messages compaction removed
    position: str | None = None  # folder and todos as they were when messages last left
    memory_index: str | None = None  # the memory index the model saw; renewed after compaction
    skills: dict[str, dict[str, str]] | None = None  # installed skills: name -> key, description; None: not looked at
    workspace_files: list[str] | None = None  # the session's files as last seen, for the host; None: not looked at
    inbox: list[MessageContent] = Field(
        default_factory=list[MessageContent],
        description=(
            "Messages the user sent while a turn runs. The loop adds them to "
            "the conversation before its next model call; any left when the "
            "turn ends are the caller's to send as the next task. Text may be "
            "appended as it is; an image goes in with ``agent.say``."
        ),
    )
