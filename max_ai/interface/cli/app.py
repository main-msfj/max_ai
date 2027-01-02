"""Interactive Textual terminal UI for a MaxAI agent.

The transcript is a stack of widgets (not a text log), so each piece of a
turn stays live: thinking folds into a one-line box, tool calls update in
place from running to done, and any block can be expanded with a click.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import shlex
import tempfile
import time
import typing as t
from contextlib import suppress
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from rich.markdown import Markdown as RichMarkdown
from rich.syntax import Syntax
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult, ScreenStackError
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Button, OptionList, Static, TextArea, Tree

from ...agents.agent import Agent
from ...background import BackgroundTask, BackgroundType, BackgroundWatcher
from ...base.sandbox import SandboxCore, TaskStatus
from ...base.session_store import CoreSessionStore
from ...base.tools import CoreTool
from ...capabilities.sandbox.local import LocalSandbox
from ...capabilities.tools.ask_user import AskUserTool
from ...capabilities.tools.spawn_agent import SpawnAgentTool
from ...capabilities.tools.todos import WriteTodosTool
from ...config import setting
from ...core.event_type import (
    CompactionEvent,
    CompactionStartEvent,
    ConnectionErrorEvent,
    CoreEvent,
    LoopNoticeEvent,
    ModelCallEvent,
    ModelResponseEvent,
    ModelRetryEvent,
    ModelStreamChunkEvent,
    QuotaWarningEvent,
    ReasoningIterationEvent,
    SubagentEvent,
    TodosEvent,
    ToolApprovalEvent,
    ToolAutoApprovalEvent,
    ToolCallEvent,
    ToolCallResponseEvent,
)
from ...core.harness.hook import HarnessLoopHook
from ...core.harness.permission import Action, Permissions, UserPermissions
from ...core.ids import short_id
from ...core.messages import HARNESS_SOURCE, AssistantMessage, Message
from ...core.model.session import SessionInfo
from ...core.tokenizer import default_counter
from ...errors.harness import UserPermissionsError
from ...types.permission import PermissionMode
from ...types.run_context import RunContext
from ...types.todos import Todo
from ...types.tool_call import ToolCallRecord, ToolResult
from ..server import AgentServer, Sent, Talk
from .activity import Activity
from .blocks import (
    BASH,
    SPINNER,
    AssistantBlock,
    CompactionBlock,
    HomeLogo,
    NoteLine,
    PastSummaryBlock,
    Question,
    QuestionForm,
    TaskNoteBlock,
    ThinkingBlock,
    TodoBlock,
    ToolBlock,
    TurnRail,
    UserBlock,
    WelcomeBox,
    _k,  # pyright: ignore[reportPrivateUsage]
    context_bar,
    time_ago,
    tool_summary,
)
from .events import event_line
from .panel import Catalog, Entry, PanelScreen, Tabs
from .settings import Rules, SettingsScreen
from .subagents import Subagent, SubagentsBar, SubagentsBlock
from .theme import (
    BACKGROUND,
    BORDER,
    BORDER_SUBTLE,
    DIM,
    ELEMENT,
    ERROR,
    MODEL,
    MUTED,
    PANEL,
    PRIMARY,
    SUCCESS,
    SYSTEM,
    TEXT,
    WARNING,
    Theme,
    shimmer,
)
from .widgets import CommandMenu, InfoPanel, PromptEditor, WorkspaceTree

if t.TYPE_CHECKING:
    from ...capabilities.middleware.span_store import SavedSpan

COMMANDS = {
    "/help": "show commands and shortcuts",
    "/tools": "a window with the agent's tools, MCP servers, skills and other agents, open at its tools",
    "/mcp": "the same window, open at the MCP servers",
    "/skills": "the same window, open at the skills",
    "/agents": "the same window, open at the other agents it can talk to",
    "/config": "a window to see and change the mode, thinking, verbose and your rules",
    "/tasks": "list the tasks running in the background, and stop one",
    "/memory": "show what the agent remembers about you, or one fact whole: /memory prefers-uv",
    "/activity": "a window with the latest 50 turns: what each did and how long each part took",
    "/resume": "pick a saved conversation and continue it",
    "/new": "start a new conversation (the current one stays saved)",
    "/session": "show this conversation's id and how to resume it",
    "/clear": "start a new conversation (same as /new)",
    "/mode": "pick the permission mode from a list, or name it: /mode auto",
    "/settings": "see and edit your permission rules as JSON",
    "/thinking": "show or hide thinking boxes",
    "/verbose": "show or hide what each tool got and gave, and runtime events",
    "/workspace": "show or hide the files of this session",
    "/theme": "show the color themes, or pick one: /theme blue",
    "/exit": "quit",
}

# What each permission mode does, said when it is picked and in /mode.
MODES = {
    PermissionMode.ASK: "a call without a rule is asked",
    PermissionMode.AUTO: "a judge model takes away the questions it is sure about",
    PermissionMode.ALWAYS_APPROVE: "nothing is asked; what is denied never runs",
}

PLACEHOLDER = 'Try "summarize this project"  ·  @file  ·  !cmd  ·  /help'
FORM_PLACEHOLDER = "↑↓ ←→ enter · 1-9 to pick · or type your own answer"
LIST_PLACEHOLDER = "↑↓ choose · enter open · esc cancel"
APPROVAL_PLACEHOLDER = "Pick an option (click, or type its number) or write a new message…"

# Rendered as their own blocks instead of a generic ToolBlock.
_ASK_USER = AskUserTool.TOOL_NAME
_WRITE_TODOS = WriteTodosTool.TOOL_NAME
_SPAWN = SpawnAgentTool.TOOL_NAME
_PLAN_OPTIONS = ("Accept", "No")  # what the user picks for a plan that waits

# Folded into the end-of-turn summary line, or shown as an error already.
_NEVER_SHOWN = {
    "user_input_request", "tool_call", "tool_call_response", "tool_approval",
    "reasoning_complete", "fatal_error",
}
# How the harness's note of a background task that ended begins.
_TASK_NOTE = HarnessLoopHook.BACKGROUND_ENDED.partition("{")[0]
_MCP_NOTE = HarnessLoopHook.TASK_ENDED.partition("{")[0]
# Seconds a ``!command`` may run.
_SHELL_TIMEOUT = 120.0


class Transcript(VerticalScroll):
    """Never takes focus: clicking a block must not steal it from the prompt."""

    can_focus = False


# A turn the agent began by itself: its first event, the rest of them, how it ends.


def read_inside(root: str, path: str, most: int) -> bytes:
    """The first ``most`` bytes of ``path`` under ``root``, checked on what was
    opened: a regular file that is still the one ``path`` leads to inside
    ``root``. A link out of the folder, swapped in before or after the open,
    is refused; so is a pipe, which is opened without waiting for a writer.
    Runs here, or as a script where the files are (it imports what it uses)."""
    import os
    import stat

    root = os.path.realpath(root)
    asked = os.path.join(root, path)
    fd = os.open(asked, os.O_RDONLY | os.O_NONBLOCK)
    try:
        opened = os.fstat(fd)
        real = os.path.realpath(asked)
        if not stat.S_ISREG(opened.st_mode) or not real.startswith(root + os.sep):
            raise OSError(f"{path} is not a file of the workspace")
        there = os.stat(real)
        if (there.st_dev, there.st_ino) != (opened.st_dev, opened.st_ino):
            raise OSError(f"{path} changed while it was opened")
        os.set_blocking(fd, True)
        chunks, left = [], most
        while left > 0:
            chunk = os.read(fd, left)
            if not chunk:
                break
            chunks.append(chunk)
            left -= len(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


class MaxAIApp(App[None]):
    """A coding-agent TUI: block transcript, live status, fold-able details."""

    TITLE = "MaxAI"
    HELD = "Task {id} ({name}) is still running. You will be told how it went when you come back."
    HELD_ASLEEP = " It sleeps with the sandbox and goes on then."
    STOPPED = "Stopped. The agent reads it with your next message."
    NO_ACTIVITY = "Activity is kept with the conversations: start the CLI with a SQLite session store."
    RULE_WIDTH = 60  # a rule longer than this is not repeated in the "always" option
    CSS = f"""
    Screen {{ background: {BACKGROUND}; layers: base overlay; }}
    #body {{ height: 1fr; }}
    #sidebar {{ dock: right; layer: overlay; width: auto; height: 100%; background: {PANEL}; border-left: solid {BORDER}; display: none; }}
    #workspace-files:focus {{ background: {PANEL}; background-tint: transparent; }}
    #files {{ width: 32; height: 100%; padding: 1 2 0 2; }}
    #preview {{ width: 56; height: 100%; padding: 1 2 0 2; border-right: solid {ELEMENT}; display: none; scrollbar-size: 1 1; scrollbar-background: {PANEL}; scrollbar-color: {ELEMENT}; }}
    #preview-title {{ height: auto; margin-bottom: 1; }}
    .sidebar-hint {{ height: 1; color: {DIM}; dock: bottom; margin-bottom: 1; }}
    .sidebar-title {{ height: 1; color: {DIM}; text-style: bold; margin-bottom: 1; }}
    #workspace-files {{ height: 1fr; background: {PANEL}; border: none; color: {MUTED}; padding: 0; scrollbar-size: 0 0; }}
    WorkspaceTree > .tree--cursor, WorkspaceTree:focus > .tree--cursor {{ background: {ELEMENT}; color: {TEXT}; text-style: none; }}
    WorkspaceTree > .tree--highlight, WorkspaceTree > .tree--highlight-line {{ background: {ELEMENT}; }}
    WorkspaceTree > .tree--guides {{ color: {BORDER_SUBTLE}; }}
        #main {{ width: 1fr; padding: 0 1; }}
    #transcript {{ height: 1fr; background: {BACKGROUND}; scrollbar-size: 1 1; padding: 0 1; scrollbar-background: {BACKGROUND}; scrollbar-background-hover: {BACKGROUND}; scrollbar-background-active: {BACKGROUND}; scrollbar-color: {ELEMENT}; scrollbar-color-hover: {PRIMARY}; scrollbar-color-active: {PRIMARY}; }}
    #request-card {{ height: auto; display: none; border: round {PRIMARY}; padding: 0 1; margin: 1 0 0 0; }}
    #request-detail {{ height: auto; max-height: 14; overflow-y: auto; color: {TEXT}; margin-bottom: 1; }}
    #decisions {{ height: auto; display: none; }}
    #decisions Button {{ width: 1fr; height: 1; min-height: 1; border: none; margin: 0; background: {PANEL}; color: {TEXT}; content-align: left middle; text-align: left; }}
    #decisions Button:hover, #decisions Button:focus {{ background: {ELEMENT}; color: {PRIMARY}; }}
    #status {{ height: 1; margin-top: 1; padding: 0 1; }}
    #subagents {{ display: none; margin-top: 1; padding: 0 1; }}
    #main.-home #subagents {{ display: none; }}
    #composer {{ height: auto; border: round {BORDER}; padding: 0 1; }}
    #composer:focus-within {{ border: round {PRIMARY}; }}
    #caret {{ width: 2; color: {PRIMARY}; text-style: bold; }}
    #prompt {{ height: auto; min-height: 1; max-height: 10; border: none; background: {BACKGROUND}; padding: 0; }}
    #usage {{ height: 2; padding: 0 1 1 1; color: {DIM}; }}
    #home, #home-meta, #home-keys {{ display: none; }}
    #main.-home {{ align: center middle; }}
    #main.-home #transcript, #main.-home #status, #main.-home #usage {{ display: none; }}
    #main.-home #home {{ display: block; width: 80; }}
    /* max_ai's own box: its round border and ❯, with the agent and model inside it. */
    #main.-home #composer, #main.-home #composer:focus-within {{
        width: 80; border: round {PRIMARY}; border-bottom: none; background: {BACKGROUND}; padding: 1 2 0 2;
    }}
    #main.-home #home-meta {{ display: block; width: 80; height: 4; border: round {PRIMARY}; border-top: none; padding: 1 2 1 4; }}
    #main.-home #home-keys {{ display: block; width: 80; height: 1; margin-top: 1; text-align: right; }}
    #main.-home #menu {{ width: 80; }}
    """
    BINDINGS = [
        Binding("escape", "interrupt", "Interrupt", priority=True),
        Binding("ctrl+t", "toggle_thinking", "Thinking", priority=True),
        Binding("ctrl+o", "toggle_verbose", "Verbose", priority=True),
        Binding("ctrl+b", "toggle_sidebar", "Workspace"),
        Binding("shift+tab", "cycle_mode", "Mode", priority=True),
        Binding(ToolBlock.SEND_KEY, "send_to_background", "Background", priority=True),
        Binding("ctrl+l", "clear_chat", "Clear screen"),
        Binding("pageup", "scroll_transcript(-1)", "Scroll up", show=False),
        Binding("pagedown", "scroll_transcript(1)", "Scroll down", show=False),
        Binding("ctrl+c", "quit", "Quit"),
    ]

    @staticmethod
    def permissions_file(agent_name: str, user_id: str) -> Path:
        """Where what a user chose for an agent is kept: their mode and their
        rules, ``~/.max_ai/permissions/<agent>/<user>.yml``."""
        agent, user = (re.sub(r"[^\w.-]+", "_", name).strip("._") or "x" for name in (agent_name, user_id))
        return setting.max_ai_home.expanduser() / "permissions" / agent / f"{user}.yml"

    def __init__(
        self,
        agent: Agent,
        *,
        show_thinking: bool = True,
        store: CoreSessionStore | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        server: AgentServer | None = None,
    ) -> None:
        super().__init__()
        self.agent = agent
        self.show_thinking = show_thinking
        self.verbose = False
        # A server given brings its user: the CLI never shows one and runs another.
        self.user_id = server.user_id if server is not None else (user_id or "user")
        # The server runs the agent, saves the conversations and watches the background
        # tasks; the CLI shows what it tells and asks the user. Without one given
        # (a test, a host of its own), the CLI makes it.
        self.own_server = server is None
        self.server = server or AgentServer(agent, store, self.user_id)
        if self.own_server:
            self.server.start()
        self.store = self.server.store
        self.permissions_error = self._load_permissions()  # with one, the CLI does not start
        self._resume_id = session_id
        # The conversation shown. It is opened in the server once the screen is up.
        self.talk = Talk(RunContext(user_id=self.user_id, session_id=session_id or short_id()))
        self.context: RunContext = self.talk.ctx
        self._request_future: asyncio.Future[str] | None = None
        self._busy = False
        self._tokens_input = 0
        self._tokens_output = 0
        self._tokens_cached = 0
        self._turn_started_at: float | None = None
        self._turn_tokens = 0
        self._frame = 0
        self._waiting = False
        # Shown instead of "Thinking…" while the harness waits to call the model again.
        self._retry: ModelRetryEvent | None = None
        self._ear: asyncio.Task[None] | None = None  # follows what the server tells of the conversation
        self._stopping: asyncio.Task[None] | None = None  # esc asked the server to stop the turn
        self._interrupting = False  # esc asked to stop: a cancel that is ours
        # Cleared while a window or a list is open: what the server tells waits for it to close.
        self._free = asyncio.Event()
        self._free.set()
        self._activity = Activity.of(self.server)  # None: the spans of the turns are not kept
        self._agent_name = agent.name
        self._form: QuestionForm | None = None
        self._todo_call_ids: set[str] = set()
        # The "approved once" line of each call that waits for its result.
        self._approved: dict[str, tuple[NoteLine, Text]] = {}
        self._own_lines: set[str] = set()  # calls whose line says only that they run: gone when they end
        self._max_iterations = 0  # the limit of model calls of the turn, said with Done in verbose
        self._in_turn = False  # a turn of the agent is being drawn
        self._rail: TurnRail | None = None  # where that turn is drawn
        # The line that closed the last turn, while nothing came after it.
        self._summary: tuple[NoteLine, Text] | None = None
        self._todos: TodoBlock | None = None
        self._compacting: CompactionBlock | None = None  # a compaction that has not ended
        self._tasks_shown = 0  # background tasks the usage line counts now
        self._skills: list[tuple[str, str]] = []  # name and description
        self._tools: dict[str, ToolBlock] = {}
        # The subagents of this conversation, by their spawn_agent call, and their blocks in the chat.
        self._subagents: dict[str, Subagent] = {}
        self._subagents_block: SubagentsBlock | None = None  # the one of the turn being drawn
        self._subagents_blocks: list[SubagentsBlock] = []
        self._subagents_window: PanelScreen | None = None  # their window, while it is open
        self._thinking: ThinkingBlock | None = None
        self._assistant: AssistantBlock | None = None
        self._home = False  # the start screen shows until something is said

    # -------- LAYOUT -----------------------------------------------------------
    def compose(self) -> ComposeResult:
        with Horizontal(id="body"):
            with Vertical(id="main"):
                yield HomeLogo(id="home")
                yield Transcript(id="transcript")
                with Vertical(id="request-card"):
                    yield Static("", id="request-detail")
                    yield Vertical(id="decisions")
                yield InfoPanel(id="info")
                yield SubagentsBar("", id="subagents")  # stays while the chat moves
                yield Static("", id="status")
                with Horizontal(id="composer"):
                    yield Static("❯", id="caret")
                    yield PromptEditor(
                        language="markdown", placeholder=PLACEHOLDER, id="prompt",
                        highlight_cursor_line=False,
                    )
                yield Static("", id="home-meta")
                yield Static(self._home_keys(), id="home-keys")
                yield CommandMenu(id="menu")
                yield Static("", id="usage")
        # Over the chat, on the right, as opencode's: the files, and one of them open.
        with Horizontal(id="sidebar"):
            with VerticalScroll(id="preview"):
                yield Static("", id="preview-title")
                yield Static("", id="preview-body")
            with Vertical(id="files"):
                yield Static("WORKSPACE", classes="sidebar-title")
                tree = WorkspaceTree("workspace", id="workspace-files")
                tree.show_root = False
                yield tree
                yield Static("enter open · esc close", classes="sidebar-hint")

    async def on_mount(self) -> None:
        # 1. The banner, and the MCP servers the agent was given.
        self.query_one("#prompt", TextArea).focus()
        await self._mount(WelcomeBox(self._agent_name))
        await self._mount(NoteLine(self._start_line()))
        # 2. The session to open, then the skills (they may be downloaded).
        transcript = self._transcript()
        shown = list(transcript.children)
        await self._open_session_on_start()
        # 3. Nothing said yet: the start screen, the box in the middle as opencode's.
        #    A session opened or a notice about it keeps the chat in sight: the
        #    same widgets, not just as many, mean nothing was added or restored.
        if list(transcript.children) == shown:
            for child in list(transcript.children):
                if isinstance(child, WelcomeBox):
                    await child.remove()
            self._home = True
            self.query_one("#main").add_class("-home")
        self._refresh_usage()
        self._refresh_status()
        self.set_interval(0.12, self._tick)
        if self.agent.skills is not None:
            self._load_skills()

    @work(group="skills")
    async def _load_skills(self) -> None:
        """The agent's skills with their descriptions, installed in the user's sandbox."""
        skills, sandbox = self.agent.skills, self.agent.sandbox
        if skills is None or sandbox is None:
            return
        try:
            box = sandbox.bind(self.user_id)
            await box.prepare()
            await skills.sync(box)
            installed = await box.installed_skills()
        except Exception as error:  # noqa: BLE001 — a bad skill must not kill the UI
            await self._write_system(f"Could not load skills: {error}", style=ERROR)
            return
        self._skills = [
            (name, installed.get(name, {}).get("description", "")) for name in skills.skills
        ]

    @property
    def _is_local(self) -> bool:
        """The agent's files are on this computer: no sandbox, or a local one."""
        return self.agent.sandbox is None or isinstance(self.agent.sandbox, LocalSandbox)

    def _box(self) -> SandboxCore | None:
        """The agent's sandbox bound to this user; None without one."""
        sandbox = self.agent.sandbox
        return sandbox.bind(self.user_id) if sandbox is not None else None

    @property
    def workspace_root(self) -> Path:
        """Where this session's files are: its folder in a local sandbox,
        else the folder the program runs in."""
        box = self._box()
        if box is None or not self._is_local:
            return Path.cwd()
        root = Path(box.session_paths(self.context.session_id or self.context.run_id)["workspace"])
        root.mkdir(parents=True, exist_ok=True)
        return root

    # -------- TRANSCRIPT -----------------------------------------------------------
    def _transcript(self) -> Transcript:
        return self.query_one("#transcript", Transcript)

    async def _mount(self, widget: Widget, *, on_rail: bool = True) -> Widget:
        if self._home:
            self._home = False
            self.query_one("#main").remove_class("-home")
        transcript = self._transcript()
        # Follow the tail only if the user hasn't scrolled up to read.
        follow = transcript.scroll_y >= transcript.max_scroll_y - 2
        self._summary = None
        # What a turn draws goes on its rail; what the user wrote starts a new one.
        on_rail = on_rail and self._in_turn and not isinstance(widget, UserBlock)
        if not on_rail:
            self._rail = None
        if on_rail:
            if self._rail is None:
                self._rail = TurnRail()
                await transcript.mount(self._rail)
            # The first block seen on a rail starts at its top, with no gap.
            if not any(child.display for child in self._rail.children):
                widget.styles.margin = (0, 0, 0, 0)
            await self._rail.mount(widget)
        else:
            await transcript.mount(widget)
        if follow:
            transcript.scroll_end(animate=False)
        return widget

    def _follow(self) -> None:
        transcript = self._transcript()
        if transcript.scroll_y >= transcript.max_scroll_y - 4:
            transcript.scroll_end(animate=False)

    @staticmethod
    def _system_line(message: str, style: str = DIM) -> Text:
        line = Text()
        line.append("○ ", style=SYSTEM if style == DIM else style)
        line.append(message, style=style)
        return line

    async def _write_system(self, message: str, style: str = DIM) -> None:
        await self._mount(NoteLine(self._system_line(message, style)))

    async def _write_user(self, value: str) -> None:
        await self._mount(UserBlock(value))

    # -------- STATUS / USAGE -----------------------------------------------------------
    def _tick(self) -> None:
        self._frame += 1
        for block in self._tools.values():
            block.tick()
        if self._compacting is not None:
            self._compacting.tick()
        if any(subagent.running for subagent in self._subagents.values()):
            self._end_sent_subagents()
            self._refresh_subagents()
        self._refresh_status()
        # A background task started or ended: the count below follows.
        if self._tasks_running() != self._tasks_shown:
            self._refresh_usage()

    def _static(self, selector: str) -> Static | None:
        """``None`` once the screen is gone — timers and a finishing worker
        can still fire while the app shuts down."""
        try:
            return self.query_one(selector, Static)
        except (NoMatches, ScreenStackError):
            return None

    def _refresh_status(self) -> None:
        status = self._static("#status")
        if status is None:
            return
        # A list to pick from says how by itself: no line about waiting.
        listed = self._form is not None and self._form.questions[0].only_options
        if not self._busy or listed:
            status.display = False
            return
        status.display = True
        if self._waiting:
            line = Text("⏸ Waiting for your answer… ", style=f"bold {WARNING}")
            line.append("(", style=MUTED)
            line.append("esc", style=f"bold {MUTED}")
            line.append(" to cancel the turn)", style=MUTED)
            status.update(line)
            return
        elapsed = int(time.monotonic() - (self._turn_started_at or time.monotonic()))
        if self._retry is not None:
            retry = self._retry
            line = Text(f"↻ Retrying in {retry.delay:.0f}s ", style=f"bold {WARNING}")
            line.append(f"({retry.reason.replace('_', ' ')}, try {retry.attempt + 1}"
                        f"/{retry.max_attempts}) ", style=MUTED)
        else:
            line = Text()
            line.append(f"{SPINNER[self._frame % len(SPINNER)]} ", style=f"bold {PRIMARY}")
            line.append_text(shimmer("Thinking…", self._frame))
            line.append(" ")
        line.append(f"{elapsed}s", style=TEXT)
        line.append(f" · ↓ {self._turn_tokens:,} tokens · ", style=DIM)
        line.append("esc", style=f"bold {MUTED}")
        line.append(" to interrupt", style=DIM)
        status.update(line)

    def _refresh_usage(self) -> None:
        """Tokens spent and the window used."""
        # 1. Tokens of this CLI's life.
        line = Text()
        if self.verbose:
            line.append("verbose · ", style=PRIMARY)
        line.append(self._agent_name, style=f"bold {PRIMARY}")
        line.append(" · ", style=DIM)
        line.append(self.agent.client.model, style=MODEL)
        # The permission mode, always in sight: the one that asks nothing as a warning.
        mode = self._mode()
        line.append(" · ", style=DIM)
        line.append(mode.value, style=self._mode_style(mode))
        # Named a total: every call sends the whole conversation again, so it
        # grows far past the window beside it.
        line.append(" · total ", style=DIM)
        line.append(f"↑ {_k(self._tokens_input)} ↓ {_k(self._tokens_output)}", style=MUTED)
        # Always shown: a zero says the provider is not reusing the prompt.
        line.append(f" · cached {_k(self._tokens_cached)}", style=DIM)
        if self._tokens_input and self._tokens_cached:
            share = round(100 * self._tokens_cached / self._tokens_input)
            line.append(f" ({share}%)", style=DIM)
        # 2. The window as the last model call shared it out.
        parts = self.context.context
        window = (parts.window if parts else 0) or self.agent.client.config.max_context_window
        used = parts.prompt + parts.tools + parts.messages if parts else 0
        line.append(" · ctx ", style=DIM)
        line.append_text(context_bar(used, window))
        # 3. The commands left running in the background, when there are some.
        self._tasks_shown = self._tasks_running()
        if self._tasks_shown:
            plural = "s" if self._tasks_shown > 1 else ""
            line.append(" · ", style=DIM)
            line.append(f"{self._tasks_shown} task{plural} running", style=f"bold {PRIMARY}")
        usage = self._static("#usage")
        if usage is not None:
            usage.update(line)
        meta = self._static("#home-meta")
        if meta is not None:
            meta.update(Text.assemble(
                (self._agent_name, f"bold {PRIMARY}"), (" · ", DIM),
                (self.agent.client.model, TEXT), ("  ", ""), (mode.value, self._mode_style(mode)),
            ))

    def _tasks_running(self) -> int:
        """The background tasks still expected, without the ones stopped from /tasks."""
        return len(BackgroundWatcher.expected(self.context) - self.talk.stopped)

    # -------- SUBAGENTS -----------------------------------------------------------
    def _refresh_subagents(self) -> None:
        """The subagents as they are now: their blocks, the bar and the window when it is open."""
        subagents = list(self._subagents.values())
        for block in self._subagents_blocks:
            if block.is_attached:
                block.tick(self._frame)
        try:
            bar = self.query_one("#subagents", SubagentsBar)
        except (NoMatches, ScreenStackError):
            return
        bar.display = bool(subagents)
        if subagents:
            bar.update(Subagent.bar(subagents, self._frame))
        # The window follows a subagent that still works: only what changed is drawn
        # again, in its place, so nothing blinks and the cursor stays.
        screen = self.screen
        if screen is not self._subagents_window or not isinstance(screen, PanelScreen) or not screen.is_attached:
            return
        old, new = screen.tabs[Subagent.TAB], Subagent.tabs(self._subagents)[Subagent.TAB]
        screen.tabs = {Subagent.TAB: new}
        rows = screen.query_one(OptionList)
        if len(old) != len(new):
            screen.show(Subagent.TAB, rows.highlighted)
            return
        for index, (was, now) in enumerate(zip(old, new, strict=True)):
            if was.line.plain != now.line.plain:
                rows.replace_option_prompt_at_index(index, now.line)
            if index == rows.highlighted and was.detail.plain != now.detail.plain:
                screen.query_one("#panel-detail", Static).update(now.detail)

    def _end_sent_subagents(self) -> None:
        """One in the background ended and the model was told: that note is its answer."""
        for call_id, subagent in self._subagents.items():
            if not subagent.sent or not subagent.running or call_id in self.context.host_tasks:
                continue
            # Only the first line says who ended: an answer may name another one.
            notes = (m.text().partition("\n") for m in reversed(self.context.messages) if m.source == HARNESS_SOURCE)
            answer = next((text for first, _, text in notes if f"with {subagent.sent} ended." in first), "")
            ended = bool(answer) and not answer.startswith("It failed: ")
            subagent.finish(
                ToolResult.success_result(call_id, answer) if ended
                else ToolResult.execution_error(call_id, answer or "It was lost.")
            )

    def _forget_subagents(self) -> None:
        """Another conversation, or this one cleared: its subagents are not shown any more."""
        self._subagents.clear()
        self._subagents_blocks.clear()
        self._subagents_block = None
        self._refresh_subagents()

    def on_subagents_bar_opened(self, event: SubagentsBar.Opened) -> None:
        """A click on the bar: the window of subagents, on the last one."""
        if not self._subagents or isinstance(self.screen, PanelScreen):
            return
        row = len(self._subagents) - 1
        screen = PanelScreen(
            "Agents", Subagent.tabs(self._subagents), hint="enter stops one that works", on_pick=self._stop_subagent,
        )
        self._subagents_window = screen
        self._info().hide()
        self.push_screen(screen)
        screen.call_after_refresh(lambda: screen.show(Subagent.TAB, row))

    async def _stop_subagent(self, call_id: str) -> Tabs:
        """Enter on a subagent that works: it alone is stopped, and the turn goes on."""
        self.server.stop_subagent(self.talk, call_id)
        return Subagent.tabs(self._subagents)

    # -------- ACTIONS -----------------------------------------------------------
    async def action_clear_chat(self) -> None:
        # Before the wait: a compaction that ends meanwhile draws its line anew.
        self._compacting = None
        await self._transcript().remove_children()
        self._rail = self._summary = None
        self._tools.clear()
        self._todos = None
        await self._write_system("Screen cleared (the conversation is kept — /clear resets it).")

    def action_scroll_transcript(self, direction: int) -> None:
        transcript = self._transcript()
        if direction < 0:
            transcript.scroll_page_up()
        else:
            transcript.scroll_page_down()

    # -------- PERMISSIONS: WHAT THE USER CHOSE, KEPT IN A FILE OF THE CLI ---------------
    def _load_permissions(self) -> str:
        """Give the agent what this user chose before, read from their file. Why it
        could not be read, or nothing. A file that is not there yet is the first start."""
        file = self.permissions_file(self.agent.name, self.user_id)
        try:
            self.agent.policy.permission = UserPermissions.from_yaml(file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return ""
        except (OSError, UserPermissionsError) as error:
            return f"Your saved permissions could not be read ({file}): {error}"
        return ""

    def _save_permissions(self) -> str:
        """Write what the user chose, whole, where only they can read it. Why it failed, or nothing."""
        file = self.permissions_file(self.agent.name, self.user_id)
        made: Path | None = None
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.parent.chmod(0o700)
            # Written apart, then put in place: a write that fails leaves the file as it was.
            # A file of its own (made 600): two CLIs open at once never share it.
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=file.parent, prefix=f"{file.name}.", delete=False
            ) as new:
                made = Path(new.name)
                new.write(self.agent.policy.permission.to_yaml())
            made.replace(file)
        except OSError as error:
            return f"Your permissions were not saved ({file}): {error}"
        finally:
            # Not put in place: it is not left behind. Failing to remove it is not said:
            # what the user is told is why the save failed.
            if made is not None:
                with suppress(OSError):
                    made.unlink(missing_ok=True)
        return ""

    def _mode(self) -> PermissionMode:
        """The permission mode in use: the policy's when it sets one, else the user's."""
        return self.agent.policy.mode

    async def _keep_mode(self, mode: PermissionMode) -> bool:
        """Keep ``mode`` as the user's and save it. False, and why is said,
        when the policy of the agent sets the mode."""
        fixed = self.agent.policy.policy.mode
        if fixed is not None:
            await self._write_system(
                f"The mode is set by this agent's policy ({fixed.value}): it cannot be changed here.",
                style=WARNING,
            )
            return False
        self.agent.policy.permission.mode = mode
        if failed := self._save_permissions():
            await self._write_system(failed, style=WARNING)
        self._refresh_usage()
        return True

    @staticmethod
    def _mode_style(mode: PermissionMode) -> str:
        if mode is PermissionMode.ALWAYS_APPROVE:
            return f"bold {WARNING}"
        return PRIMARY if mode is PermissionMode.AUTO else MUTED

    def _mode_note(self, mode: PermissionMode) -> str:
        """What ``mode`` does here, with what this agent's judge and sandbox change in it."""
        note = MODES[mode]
        if mode is PermissionMode.AUTO and not setting.harness_judge_model:
            note += "; no judge model is set (HARNESS_JUDGE_MODEL), so it asks as ask does"
        if mode is PermissionMode.ALWAYS_APPROVE:
            box = self.agent.sandbox
            if box is None or not box.isolated:
                note += "; commands run on your own machine"
        return note

    async def _set_mode(self, mode: PermissionMode) -> None:
        """Keep ``mode`` for this user and say what it does."""
        if not await self._keep_mode(mode):
            return
        line = Text("mode: ", style=DIM)
        line.append(mode.value, style=self._mode_style(mode))
        line.append(f" · {self._mode_note(mode)}", style=DIM)
        await self._mount(NoteLine(line), on_rail=False)

    async def action_cycle_mode(self) -> None:
        """shift+tab: the next mode, around."""
        modes = list(PermissionMode)
        await self._set_mode(modes[(modes.index(self._mode()) + 1) % len(modes)])

    async def _mode_command(self, name: str) -> None:
        """``/mode``: pick one from the list; ``/mode name``: that one."""
        # 1. Without a name, the list to pick from.
        if not name:
            self._mode_picker()
            return
        # 2. With one, it is kept for this user.
        try:
            mode = PermissionMode(name)
        except ValueError:
            names = ", ".join(mode.value for mode in PermissionMode)
            await self._write_system(f"Unknown mode {name} — pick one of: {names}.", style=ERROR)
            return
        await self._set_mode(mode)

    @work(exclusive=True, group="agent")
    async def _mode_picker(self) -> None:
        """The three modes as a list (same form as /resume); the one in use is said."""
        modes = list(PermissionMode)
        question = Question(
            record_id="mode", text="Permission mode", header="Mode", only_options=True,
            options=[
                (mode.value + (" (in use)" if mode is self._mode() else ""), self._mode_note(mode))
                for mode in modes
            ],
            values=[mode.value for mode in modes],
        )
        picked = await self._pick(question)
        if picked:
            await self._set_mode(PermissionMode(picked))

    async def _settings_command(self) -> None:
        """``/settings``: the user's own rules in an editor, changed whole."""
        self._edit_rules()

    @work(exclusive=True, group="agent")
    async def _edit_rules(self) -> None:
        """``/settings``: the editor of the rules, on its own."""
        await self._change_rules()

    def _rules(self) -> Rules:
        """The user's rules as they are now."""
        chosen = self.agent.policy.permission
        return {"allow": list(chosen.allow), "ask": list(chosen.ask), "deny": list(chosen.deny)}

    async def _change_rules(self) -> None:
        """The editor, then what it holds takes the place of the user's rules and is saved."""
        before = self._rules()
        # 1. The editor; esc leaves them as they were.
        self._hold()  # a turn that starts now would be drawn under the editor
        self._busy = True
        try:
            after = await self.push_screen_wait(SettingsScreen(before, self.agent.policy.policy))
        finally:
            self._busy = self._in_turn  # a turn may run below; one that ended meanwhile is over
            self._free.set()
            self._refresh_status()
        if after is None:
            return
        # 2. The three lists, whole; then the file, whole.
        chosen = self.agent.policy.permission
        chosen.allow, chosen.ask, chosen.deny = after["allow"], after["ask"], after["deny"]
        if failed := self._save_permissions():
            await self._write_system(failed, style=WARNING)
            return
        gone = sum(rule not in after[kind] for kind in before for rule in before[kind])
        new = sum(rule not in before[kind] for kind in after for rule in after[kind])
        said = f"{new} added, {gone} taken out" if new or gone else "nothing changed"
        await self._write_system(f"permissions: {said}", style=SUCCESS)

    async def _pick(self, question: Question) -> str:
        """One list to pick from; what was picked, or nothing when esc left it."""
        self._hold()  # a turn that starts now would close the list
        self._info().hide()  # a panel left open would take the first esc
        self._busy, self._interrupting = True, False
        try:
            answers = (await self._ask_form([question])).get(question.record_id, {})
        except asyncio.CancelledError:
            # esc cancels the wait; anything else (app exit) must propagate.
            if not self._interrupting:
                raise
            return ""
        finally:
            # A turn may run below; one that ended meanwhile is over.
            self._busy, self._interrupting = self._in_turn, False
            self._free.set()
            self._refresh_status()
        return str(answers.get(question.text) or "").strip()

    async def _theme(self, name: str) -> None:
        """``/theme``: the themes there are; ``/theme name``: keep one."""
        # 1. Without a name, the list, with the one in use marked.
        if not name:
            line = Text("Themes: ", style=DIM)
            for index, theme in enumerate(Theme.THEMES):
                line.append(" · " if index else "", style=DIM)
                line.append(theme, style=f"bold {Theme.THEMES[theme][0]}")
                line.append(" (in use)" if theme == Theme.chosen() else "", style=DIM)
            line.append("   pick one with /theme name", style=DIM)
            await self._mount(NoteLine(line))
            return

        # 2. With one, it is kept; the colors are read when the CLI starts.
        try:
            Theme.save(name)
        except (ValueError, OSError) as error:
            await self._write_system(str(error), style=ERROR)
            return
        await self._write_system(
            f"Theme saved: {name}. It shows the next time you open the CLI.", style=SUCCESS
        )

    def action_toggle_sidebar(self) -> None:
        """Show or hide the session's files, listed again each time it opens."""
        sidebar = self.query_one("#sidebar")
        sidebar.display = not sidebar.display
        # A file still on its way is dropped too, or it would open on the next ctrl+b.
        self._close_preview()
        if sidebar.display:
            self.query_one("#workspace-files").focus()
        else:
            self.query_one("#prompt").focus()
        self._refresh_workspace()

    # What the panel can show: text. A PDF, Word or other binary file is only named.
    BINARY = frozenset({
        ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".odt", ".png", ".jpg",
        ".jpeg", ".gif", ".webp", ".zip", ".gz", ".tar", ".mp3", ".mp4", ".exe", ".so", ".db",
    })
    PREVIEW_BYTES = 40_000

    def _close_preview(self) -> None:
        """Hide the open file, and drop a read still on its way."""
        self.workers.cancel_group(self, "preview")
        self.query_one("#preview").display = False

    async def on_tree_node_selected(self, event: Tree.NodeSelected[str]) -> None:
        """Enter on a file of the panel: open it beside the list."""
        node = event.node
        if node.allow_expand or node.data is None or not isinstance(event.control, WorkspaceTree):
            return
        self._open_file(node.data)

    @work(group="preview", exclusive=True)
    async def _open_file(self, path: str) -> None:
        preview = self.query_one("#preview", VerticalScroll)
        title, body = self._static("#preview-title"), self._static("#preview-body")
        if title is None or body is None:
            return
        suffix = Path(path).suffix.lower()
        heading = Text(Path(path).name, style=f"bold {TEXT}")
        if path != Path(path).name:
            heading.append(f"  {path}", style=DIM)
        # 1. What cannot be read as text: said, not shown.
        text: str | None = None
        failed = False
        if suffix not in self.BINARY:
            try:
                text = await self._read_file(path)
            except Exception:  # noqa: BLE001 — the panel must not kill the UI
                failed = True
            if text is not None and "\x00" in text:
                text = None
        if failed:
            title.update(heading)
            body.update(Text("Could not read this file: it may have been moved or deleted.", style=MUTED))
        elif text is None:
            kind = suffix[1:].upper() or "this"
            title.update(heading)
            body.update(Text(f"A {kind} file can't be shown here. Only text files open in this panel.", style=MUTED))
        else:
            lines = text.count("\n") + 1
            heading.append(f"  · {lines} lines", style=DIM)
            title.update(heading)
            if suffix in (".md", ".markdown"):
                body.update(RichMarkdown(text, code_theme="monokai"))
            else:
                lexer = Syntax.guess_lexer(path, text)
                body.update(Syntax(text, lexer, theme="monokai", background_color=PANEL, line_numbers=True,
                                   word_wrap=False, indent_guides=False))
        preview.display = True
        preview.scroll_home(animate=False)

    async def _read_file(self, path: str) -> str:
        """The start of a file of the session's workspace, where the files are."""
        box = self._box()
        if box is None:
            data = await asyncio.to_thread(read_inside, str(Path.cwd()), path, self.PREVIEW_BYTES)
            return data.decode(errors="replace")
        sid = self.context.session_id or self.context.run_id
        workspace = box.session_paths(sid)["workspace"].rstrip("/")
        # Read as the agent, not as the harness, and only inside its folder:
        # a link to a file of the harness shows nothing.
        script = inspect.getsource(read_inside) + (
            "import sys\n"
            "sys.stdout.buffer.write(read_inside(sys.argv[1], sys.argv[2], int(sys.argv[3])))\n"
        )
        command = shlex.join(["python3", "-c", script, workspace, path, str(self.PREVIEW_BYTES)])
        result = await box.execute_command(command)
        if result.timed_out or result.exit_code != 0:
            raise OSError(f"could not read {path}")
        return result.stdout

    @work(group="workspace", exclusive=True)
    async def _refresh_workspace(self) -> None:
        """List the session's files where they are and draw them. Only
        while the panel is open; a listing that fails leaves it as it was."""
        if not self.query_one("#sidebar").display:
            return
        try:
            printed = await self._list_workspace()
        except Exception:  # noqa: BLE001 — the panel must not kill the UI
            return
        self.query_one("#workspace-files", WorkspaceTree).show(WorkspaceTree.read(printed))

    async def _list_workspace(self) -> str:
        """What the listing prints: run in the sandbox, or here without one."""
        box = self._box()
        # 1. With a sandbox, its own session folder, wherever that machine is.
        if box is not None:
            await box.prepare()
            sid = self.context.session_id or self.context.run_id
            command = WorkspaceTree.command(box.session_paths(sid)["workspace"])
            return (await box.execute_command(command, harness=True)).stdout

        # 2. Without one, the folder the program runs in.
        process = await asyncio.create_subprocess_shell(
            WorkspaceTree.command(str(Path.cwd())), stdout=asyncio.subprocess.PIPE,
        )
        printed, _ = await process.communicate()
        return printed.decode("utf-8", errors="replace")

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Under a window only esc and quit are the app's: its other keys
        would change what the window shows."""
        stack = self.screen_stack  # empty while the app starts or closes
        return action in ("interrupt", "quit") or not (stack and isinstance(stack[-1], ModalScreen))

    def action_toggle_thinking(self) -> None:
        self.show_thinking = not self.show_thinking
        for block in self.query(ThinkingBlock):
            block.display = self.show_thinking
        self._refresh_usage()

    async def action_toggle_verbose(self) -> None:
        self.verbose = not self.verbose
        # Every tool block follows: its card of IN and OUT shows only in verbose.
        for block in self.query(ToolBlock):
            block.set_brief(not self.verbose)
        self._refresh_usage()

    def action_interrupt(self) -> None:
        # 1. Esc first closes what is open on top: the editor, panel, typing, menu.
        if isinstance(self.screen, (SettingsScreen, PanelScreen)):
            self.screen.action_leave()
            return
        if isinstance(self.screen, HelpScreen):
            self.screen.dismiss()
            return
        if self.query_one("#preview").display:
            self._close_preview()
            self.query_one("#workspace-files").focus()
            return
        if self.query_one("#sidebar").display:
            self.action_toggle_sidebar()
            return
        if self._info().display:
            self._info().hide()
            return
        if self._form is not None and self._form.typing:
            self._form.stop_typing()
            return
        if self._menu().display:
            self._close_menu()
            return
        # 2. Then it stops the run, or the wait for an answer; what ran stays.
        future = self._request_future
        if future is not None and not future.done():
            self._interrupting = True
            future.cancel()
        elif self.talk.busy:
            self._interrupting = True
            self._stopping = asyncio.ensure_future(self.server.stop(self.talk))

    def action_stop_subagent(self, call_id: str) -> None:
        """The stop button of one subagent: it alone is stopped, and the turn goes on."""
        self.server.stop_subagent(self.talk, call_id)

    def action_send_to_background(self) -> None:
        # Only a command or an MCP call the turn waits for can go; the agent knows which.
        if any(block.running for block in self._tools.values()):
            self.server.to_background(self.talk)

    async def action_submit_prompt(self) -> None:
        waiting = self._request_future is not None and not self._request_future.done()
        prompt = self.query_one("#prompt", TextArea)
        selected = self._menu().selected if self._menu().display else None
        if selected is not None:
            # Enter on a highlighted entry runs it, keeping any typed args.
            typed = prompt.text.strip().split(maxsplit=1)
            prompt.text = selected[0] + (f" {typed[1]}" if len(typed) > 1 else "")
            self._close_menu()
        value = prompt.text.strip()
        # A message during a run goes to the inbox; the loop reads it on its next call.
        if self._busy and not waiting:
            if not self.talk.busy or not value:
                return
            prompt.text = ""
            # A command runs now; the turn goes on below and is drawn when its window closes.
            if value.startswith("/"):
                await self._run_command(value)
                return
            if value.startswith("!"):
                await self._write_system(self.TURN_RUNS.format(command="a ! command"))
                return
            await self._write_user(value)
            self.server.send(self.talk, self._expand_file_mentions(value))
            return
        prompt.text = ""
        if value:
            self._info().hide()
        if waiting and self._form is not None:
            self._form.enter(value or None)
            if not self._form.typing:
                prompt.placeholder = self._form_placeholder()
            return
        if not value:
            return
        if waiting and self._request_future is not None:
            self._request_future.set_result(value)
            return
        if value.startswith("/"):
            await self._run_command(value)
            return
        await self._write_user(value)
        if value.startswith("!"):
            self._begin_busy()
            self._run_shell(value[1:].strip())
        else:
            self._start_turn(self._expand_file_mentions(value))

    def on_unmount(self) -> None:
        self._stop_hearing()
        if not self.own_server:
            return
        # A server of the CLI's own ends with it: no turn or watch goes on, and its spans are closed.
        for talk in self.server.talks.values():
            talk.left = True  # a turn cancelled here starts no watch on its way out
            for running in (talk.watch, talk.job):
                if running is not None:
                    running.cancel()
        if self._activity is not None:
            self._activity.close()

    # -------- WHAT THE SERVER TELLS ---------------------------------------------------
    def _hear(self) -> None:
        """Follow what the server tells of the conversation shown."""
        self._stop_hearing()
        self._ear = asyncio.ensure_future(self._listen(self.talk))

    def _stop_hearing(self) -> None:
        ear, self._ear = self._ear, None
        if ear is not None:
            ear.cancel()

    async def _hear_held(self) -> None:
        """Listen to the conversation now, and draw what it tells once the caller frees it."""
        self._hold()
        self._hear()
        await asyncio.sleep(0)  # the listener takes its place before anything else runs

    def _hold(self) -> None:
        """A window or a list opens: what the server tells is drawn once it closes."""
        self._free.clear()

    async def _listen(self, talk: Talk) -> None:
        """Draw what the server tells of ``talk``, and ask the user when its calls wait."""
        answered = False  # tools answered since the files were last listed
        async for told in self.server.listen(talk):
            await self._free.wait()
            try:
                # 1. How a turn ended, calls that wait, or a task that still runs.
                if isinstance(told, dict):
                    await self._told(talk, told)
                    continue
                # 2. An event of a turn. One the agent began by itself is a turn too.
                self._turn_begins()
                if isinstance(told, ToolCallResponseEvent):
                    answered = True
                elif isinstance(told, ModelCallEvent) and answered:
                    answered = False
                    self._refresh_workspace()  # the tools may have changed the files
                await self._write_event(told)
            except Exception as error:  # noqa: BLE001 — what cannot be drawn must not kill the UI
                await self._write_system(f"Failed: {error}", style=ERROR)
                if not talk.busy:
                    await self._turn_ends()

    async def _told(self, talk: Talk, told: Sent) -> None:
        kind = told["event_type"]
        # 1. A background task still runs at the server's last look: said once.
        if kind == "task_running":
            sandbox = self.agent.sandbox
            bash = told["type"] == BackgroundType.BASH.value
            asleep = bash and sandbox is not None and sandbox.freeze
            text = self.HELD.format(id=told["id"], name=told["name"])
            await self._write_system(text + (self.HELD_ASLEEP if asleep else ""))
            return
        # 2. Calls wait for the user: asked one by one. What is typed instead of an
        #    answer is a new message, and the agent closes the calls still open.
        if kind == "waiting":
            self._turn_begins()
            self._close_finished_blocks()
            try:
                message = await self._resolve_requests()
            except asyncio.CancelledError:
                # Esc at a question gives up the calls that wait; anything else goes up.
                if not self._interrupting:
                    raise
                await self.server.stop(talk)
                return
            if message is not None:
                self.server.send(talk, message)
            return
        # 3. The turn is over: how it ended.
        if kind == "done":
            await self._write_turn_summary(told)
        elif kind == "stopped":
            await self._draw_interrupted()
        else:
            await self._write_system(f"Failed: {told['error']}", style=ERROR)
        await self._turn_ends()

    def _turn_begins(self) -> None:
        """A turn is drawn from here. One nobody asked for starts its clock too."""
        if not self._busy:
            self._begin_busy()
        self._in_turn = True

    async def _turn_ends(self) -> None:
        await self._finish_assistant()
        # A compaction the turn was stopped in never ends: its line goes.
        if self._compacting is not None:
            await self._compacting.remove()
            self._compacting = None
        self._close_finished_blocks()
        self._in_turn, self._rail = False, None
        self._refresh_workspace()
        self._busy = self._waiting = self._interrupting = False
        self._request_future = None
        self._refresh_status()
        self._refresh_usage()
        self.query_one("#prompt", TextArea).focus()

    def _begin_busy(self) -> None:
        self._busy = True
        self._turn_started_at = time.monotonic()
        self._retry = None
        self._turn_tokens = 0
        self._todos = None
        self._refresh_status()

    def _start_turn(self, task: str) -> None:
        # The server takes no message in a conversation at its maximum length.
        try:
            self.server.send(self.talk, task)
        except ValueError as error:
            self.call_later(self._write_system, str(error), WARNING)
            return
        self._begin_busy()
        self._in_turn = True

    async def on_prompt_editor_submitted(self, event: PromptEditor.Submitted) -> None:
        await self.action_submit_prompt()

    # -------- SLASH MENU -----------------------------------------------------------
    def _menu(self) -> CommandMenu:
        return self.query_one("#menu", CommandMenu)

    def _close_menu(self) -> None:
        self._menu().hide()
        self.query_one("#prompt", PromptEditor).menu_open = False

    def _menu_entries(self) -> list[tuple[str, str, str]]:
        entries = [(cmd, desc, "command") for cmd, desc in COMMANDS.items()]
        entries += [(f"/{name}", description, "skill") for name, description in self._skills]
        return entries

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Open the slash menu while typing a ``/command`` (before any space)."""
        text = event.text_area.text
        if self._pick_by_number(event.text_area, text):
            return
        if self._form is not None:
            return
        if not text.startswith("/") or "\n" in text or " " in text:
            self._close_menu()
            return
        matches = [entry for entry in self._menu_entries() if entry[0].startswith(text.lower())]
        if not matches:
            self._close_menu()
            return
        self._menu().show(matches, PRIMARY)
        self.query_one("#prompt", PromptEditor).menu_open = True

    def _form_placeholder(self) -> str:
        form = self._form
        listed = form is not None and form.questions[0].only_options
        return LIST_PLACEHOLDER if listed else FORM_PLACEHOLDER

    def _pick_by_number(self, prompt: TextArea, text: str) -> bool:
        """While a question or approval waits, a lone digit picks that option."""
        future = self._request_future
        if len(text) != 1 or not text.isdigit() or future is None or future.done():
            return False
        number = int(text)
        if self._form is not None:
            picked = self._form.pick_number(number)
        else:
            buttons = list(self.query_one("#decisions", Vertical).query(Button))
            picked = 1 <= number <= len(buttons)
            if picked:
                future.set_result(re.sub(r"^\d+\.\s+", "", str(buttons[number - 1].label)))
        if picked:
            prompt.text = ""
        return picked

    def on_prompt_editor_menu_move(self, event: PromptEditor.MenuMove) -> None:
        if self._form is not None:
            self._form.move(event.delta)
            self.query_one("#prompt", PromptEditor).placeholder = self._form_placeholder()
            return
        self._menu().move(event.delta)

    def on_prompt_editor_tab_move(self, event: PromptEditor.TabMove) -> None:
        if self._form is not None:
            self._form.switch(event.delta)
            self.query_one("#prompt", PromptEditor).placeholder = self._form_placeholder()

    def on_question_form_typing_finished(self, event: QuestionForm.TypingFinished) -> None:
        prompt = self.query_one("#prompt", PromptEditor)
        prompt.placeholder = self._form_placeholder()
        prompt.focus()

    def on_question_form_completed(self, event: QuestionForm.Completed) -> None:
        future = self._request_future
        if event.form is self._form and future is not None and not future.done():
            future.set_result("")

    def on_prompt_editor_menu_complete(self, event: PromptEditor.MenuComplete) -> None:
        selected = self._menu().selected
        if selected is None:
            return
        prompt = self.query_one("#prompt", TextArea)
        prompt.text = selected[0] + " "
        prompt.move_cursor(prompt.document.end)
        self._close_menu()

    # The commands that open a window, and the tab of the agent's window each opens at.
    WINDOWS: t.ClassVar[dict[str, str]] = {
        "/tools": Catalog.TOOLS, "/mcp": Catalog.MCP, "/skills": Catalog.SKILLS, "/agents": Catalog.AGENTS,
        "/config": "", "/activity": "",
    }

    async def _open(self, command: str) -> None:
        """A command that opens a window, also while a turn runs."""
        if command == "/config":
            self._show_config()
        elif command != "/activity":
            self._show_catalog(self.WINDOWS[command])
        elif self._activity is None:
            await self._write_system(self.NO_ACTIVITY)
        else:
            self._show_activity(self._activity)

    async def _window(self, screen: PanelScreen) -> str | None:
        """A window over the chat until it is closed: what was picked in it, if anything."""
        self._hold()  # a turn that starts now would be drawn under the window
        self._info().hide()  # a panel left open would take the first esc
        self._busy = True
        try:
            return await self.push_screen_wait(screen)
        finally:
            self._busy = self._in_turn  # a turn may run below; one that ended meanwhile is over
            self._free.set()
            self._refresh_status()

    @work(exclusive=True, group="agent")
    async def _show_catalog(self, tab: str) -> None:
        """The agent's tools, MCP servers, skills and remote agents in one window, open at ``tab``."""
        servers = [server.server_id for server in self.agent.mcp]
        tabs = Catalog.tabs(await self._all_tools(), servers, self._skills, self.agent.a2a)
        picked = await self._window(PanelScreen("Agent", tabs, tab, hint="enter on a skill writes it"))
        # A skill picked is left written in the message, ready for its task.
        if picked:
            prompt = self.query_one("#prompt", TextArea)
            prompt.text = picked
            prompt.move_cursor(prompt.document.end)
            prompt.focus()

    @work(exclusive=True, group="agent")
    async def _show_config(self) -> None:
        """``/config``: a tab each for the mode, thinking, verbose and the rules; enter picks the row."""
        first = ""
        while True:
            # 1. The window, with the rules as they are now.
            rules = self._rules()
            picked = await self._window(PanelScreen(
                "Config", self._config(rules), first, hint="enter pick", on_pick=partial(self._config_change, rules),
            ))
            # 2. The rules have their own editor; when it closes, back to the window on their tab.
            if picked != self.RULES:
                return
            await self._change_rules()
            first = self.RULES

    RULES: t.ClassVar[str] = "Settings"  # the tab of the rules, and the key of its row that opens the editor

    async def _config_change(self, rules: Rules, key: str) -> Tabs | None:
        """Enter on a row of /config: what it names is set, and the tabs again. None: the rules, edited apart."""
        name, _, value = key.partition(":")
        if name == "mode":
            await self._keep_mode(PermissionMode(value))
        elif name == "thinking" and (value == "shown") != self.show_thinking:
            self.action_toggle_thinking()
        elif name == "verbose" and (value == "on") != self.verbose:
            await self.action_toggle_verbose()
        elif name == self.RULES:
            return None
        return self._config(rules)

    def _config(self, rules: Rules) -> Tabs:
        """The tabs of /config: under each, what it can be set to, the one in use marked."""
        # 1. The mode, thinking and verbose: a row for each value they take.
        thinking = "shown" if self.show_thinking else "hidden"
        verbose = "on" if self.verbose else "off"
        tabs: Tabs = {
            "Mode": [
                self._choice("mode", mode.value, mode is self._mode(), self._mode_note(mode), "shift+tab in the chat")
                for mode in PermissionMode
            ],
            "Thinking": [
                self._choice("thinking", "shown", thinking == "shown", "What the model thinks before it answers, "
                             "folded into a one-line box above its answer.", "ctrl+t in the chat"),
                self._choice("thinking", "hidden", thinking == "hidden", "Only the answer is seen. What it thought "
                             "is kept: showing it again brings it back.", "ctrl+t in the chat"),
            ],
            "Verbose": [
                self._choice("verbose", "off", verbose == "off", "A tool is one line: what it did.",
                             "ctrl+o in the chat"),
                self._choice("verbose", "on", verbose == "on", "What each tool got and gave, and the runtime "
                             "events of the turn.", "ctrl+o in the chat"),
            ],
        }
        # 2. The rules: a row to edit them, then each one as it is kept.
        kept = {kind: rules.get(kind, []) for kind in Permissions.KINDS}
        whole = Text("your permissions\n", style=f"bold {PRIMARY}")
        whole.append(f"{SettingsScreen.counts(kept)} · they count at once\n\n", style=MUTED)
        whole.append(json.dumps(kept, indent=2), style=TEXT)
        tabs[self.RULES] = [Entry(Text("edit the rules as JSON", style=f"bold {TEXT}"), whole, key=self.RULES)]
        for kind, rule in ((kind, rule) for kind in kept for rule in kept[kind]):
            line = Text(f"{kind:<7}", style=MUTED).append(rule, style=TEXT)
            tabs[self.RULES].append(Entry(line, Text(f"{kind}\n", style=f"bold {PRIMARY}").append(rule, style=TEXT)))
        return tabs

    @staticmethod
    def _choice(name: str, value: str, used: bool, about: str, also: str) -> Entry:
        """One value a thing of /config can take: its row, and at the right what it does."""
        line = Text("● " if used else "○ ", style=PRIMARY if used else MUTED)
        line.append(value, style=f"bold {TEXT}" if used else MUTED)
        line.append("   in use" if used else "", style=MUTED)
        detail = Text(f"{value}\n", style=f"bold {PRIMARY}")
        detail.append(f"enter picks it · {also}\n\n", style=MUTED)
        detail.append(about, style=TEXT)
        return Entry(line, detail, key=f"{name}:{value}")

    TURN_RUNS: t.ClassVar[str] = "A turn is running: run {command} when it ends."

    async def _run_command(self, value: str) -> None:
        self._close_menu()
        command, _, args = value.partition(" ")
        command = command.lower()
        # 1. A skill's name runs a turn that asks for that skill.
        skill = next((name for name, _ in self._skills if f"/{name}" == command), None)
        # A turn runs: what starts another or leaves the conversation waits for its end.
        if self.talk.busy and (skill is not None or command in ("/new", "/clear", "/resume")):
            await self._write_system(self.TURN_RUNS.format(command=command))
            return
        if skill is not None:
            await self._write_user(value)
            task = f'Use the "{skill}" skill.' + (f" {args.strip()}" if args.strip() else "")
            self._start_turn(task)
            return
        # 2. The CLI's own commands.
        if command == "/help":
            self._info().hide()
            await self.push_screen(HelpScreen(self._help()))
        elif command in self.WINDOWS:
            await self._open(command)
        elif command == "/tasks":
            await self._show_tasks()
        elif command == "/memory":
            await self._show_memory(args.strip())
        elif command in ("/new", "/clear"):
            session_id = short_id()
            await self._switch_to(session_id, f"New conversation · session {session_id}.")
        elif command == "/session":
            await self._write_system(self._session_line())
        elif command == "/resume":
            self._resume_picker(args.strip() or None)
        elif command == "/thinking":
            self.action_toggle_thinking()
            await self._write_system(f"Thinking {'shown' if self.show_thinking else 'hidden'}.")
        elif command == "/verbose":
            await self.action_toggle_verbose()
            await self._write_system(f"Verbose {'on' if self.verbose else 'off'}.")
        elif command == "/workspace":
            self.action_toggle_sidebar()
        elif command == "/mode":
            await self._mode_command(args.strip().lower())
        elif command == "/settings":
            await self._settings_command()
        elif command == "/theme":
            await self._theme(args.strip().lower())
        elif command in ("/exit", "/quit"):
            self.exit()
        else:
            await self._write_system(f"Unknown command {command} — try /help.", style=ERROR)

    @staticmethod
    def _home_keys() -> Text:
        """The keys under the start screen's box."""
        line = Text()
        for key, what in (("/help", "commands"), ("ctrl+b", "workspace"), ("shift+tab", "mode")):
            line.append(key, style=f"bold {TEXT}")
            line.append(f" {what}   ", style=DIM)
        line.rstrip()
        return line

    @staticmethod
    def _help() -> Text:
        """The commands and the keys, for /help."""
        body = Text("Commands\n", style="bold")
        for cmd, desc in COMMANDS.items():
            body.append(f"  {cmd:<12}", style=f"bold {PRIMARY}")
            body.append(f"{desc}\n", style=MUTED)
        body.append("\nShortcuts\n", style="bold")
        for keys, desc in (
            ("enter", "send · shift+enter or ctrl+j for a new line"),
            ("esc", "interrupt the running turn"),
            ("ctrl+t", "thinking on/off"),
            ("ctrl+o", "verbose on/off: IN and OUT of each tool, and runtime events"),
            ("ctrl+b", "workspace"),
            ("shift+tab", "next permission mode: ask, auto, always-approve"),
            (ToolBlock.SEND_KEY, "send the running command to the background"),
            ("ctrl+l", "clear the screen"),
            ("pgup/pgdn", "scroll the conversation"),
            ("@path", "attach a workspace file"),
            ("!cmd", "run a shell command in the workspace"),
            ("/ ↑↓ tab", "open, move through and complete the command menu"),
            ("1-9", "pick an option of a question or approval"),
            ("click", "expand/collapse thinking and tool output; run a menu command"),
        ):
            body.append(f"  {keys:<12}", style=f"bold {PRIMARY}")
            body.append(f"{desc}\n", style=MUTED)
        return body

    async def _all_tools(self) -> list[CoreTool]:
        """Every tool of a run, MCP ones included; the agent's own if MCP fails."""
        try:
            registry = await self.agent._registry()  # pyright: ignore[reportPrivateUsage]
        except Exception as error:  # noqa: BLE001 — a server down must not kill the UI
            await self._write_system(f"Could not reach the MCP servers: {error}", style=WARNING)
            return list(self.agent.tools)
        return registry.all_tools()

    @staticmethod
    def _first_line(text: str | None) -> str:
        lines = (text or "").strip().splitlines()
        return lines[0][:80] if lines else ""

    async def _show_memory(self, name: str) -> None:
        """``/memory``: the user's facts, one line each; ``/memory <name>``: one whole.
        Only shown: the agent is the one that changes them."""
        # 1. Read through the server; an error is said, never raised.
        try:
            facts = [] if name else await self.server.facts()
            fact = await self.server.fact(name) if name else None
        except Exception as error:  # noqa: BLE001 — the panel must not kill the UI
            self._show("Memory", Text(str(error), style=WARNING))
            return
        # 2. One fact: its fields, then its content.
        if name:
            if fact is None:
                self._show("Memory", Text(f"No fact named {name!r}. /memory lists them.", style=MUTED))
                return
            body = Text(f"{fact.name}", style=f"bold {PRIMARY}")
            body.append(f"  {fact.type}\n", style=DIM)
            body.append(f"{fact.description}\n\n", style=TEXT)
            body.append(fact.content, style=TEXT)
            self._show("Memory", body)
            return
        # 3. The list: name, kind and its line.
        if not facts:
            self._show("Memory", Text("Nothing remembered yet.", style=MUTED))
            return
        body = Text()
        for one in facts:
            body.append(f"  {one.name}", style=f"bold {PRIMARY}")
            body.append(f" ({one.type})" if one.type else "", style=DIM)
            body.append(f"  {one.description}\n", style=TEXT)
        body.append("\n/memory <name> shows one whole.", style=DIM)
        self._show("Memory", body)

    async def _show_tasks(self) -> None:
        """The background tasks of this conversation, of bash, the MCP servers
        and other agents: a list to stop one while some run, else how each ended."""
        # 1. Some still run: a list to stop one from here.
        try:
            found = await self.server.tasks(self.talk)
        except Exception:  # noqa: BLE001 — the list must not kill the UI
            found = []
        running = [
            task for task in found
            if task.state is TaskStatus.RUNNING and (task.type, task.id) not in self.talk.stopped
        ]
        if running:
            self._stop_task(running)
            return
        # 2. None runs: bash's as the sandbox keeps them, the others until the model is told.
        box, sid = self._box(), self.context.session_id
        body = Text()
        try:
            kept = await box.tasks(sid, lines=0) if box is not None and sid else []
        except Exception as error:  # noqa: BLE001 — the panel must not kill the UI
            kept = []
            body.append(f"  Bash's could not be read: {error}\n", style=WARNING)
        others = [task for task in found if task.type is not BackgroundType.BASH]
        if not kept and not others and not body:
            self._show("Background tasks", Text("None in this conversation.", style=MUTED))
            return
        # 3. One line each: its kind and id, how it is, when it started, what it runs.
        for task in kept:
            said = task.state.value + (f" ({task.code})" if task.code is not None else "")
            ago = self._ago(time.time() - task.started)
            live = task.state is TaskStatus.RUNNING
            body.append_text(self._task_line(BackgroundType.BASH, task.id, said, ago, task.command, live))
        for task in others:
            said = "stopped" if (task.type, task.id) in self.talk.stopped else task.state.value
            body.append_text(self._task_line(task.type, task.id, said, "", task.name, False))
        body.append("\nThe agent is told when one ends. While one runs, /tasks stops it.", style=DIM)
        self._show("Background tasks", body)

    @classmethod
    def _task_line(cls, kind: BackgroundType, task_id: str, said: str, ago: str, name: str, live: bool) -> Text:
        """One background task as a line; a long id is cut to its first characters."""
        line = Text(f"  {kind.value:<6}{task_id.rpartition('/')[2][:8]:<10}", style=f"bold {PRIMARY}")
        line.append(f"{said:<12}", style=TEXT if live else MUTED)
        line.append(f"{ago:<10}", style=DIM)
        line.append(f"{cls._first_line(name)}\n", style=TEXT if live else MUTED)
        return line

    @work(exclusive=True, group="agent")
    async def _show_activity(self, activity: Activity) -> None:
        """The latest turns of this conversation with all each did, in a window of its own."""
        # 1. The turns kept, the newest first, each with its spans.
        sid = self.context.session_id or ""

        def read() -> list[tuple[SavedSpan, list[SavedSpan]]]:
            return [(turn, activity.spans(turn.trace_id)) for turn in activity.turns(self.user_id, sid)]

        try:
            turns = await asyncio.to_thread(read)
            rows = Activity.entries(turns)
        except Exception as error:  # noqa: BLE001 — the window must not kill the UI
            await self._write_system(f"The activity could not be read: {error}", style=ERROR)
            return
        # /new or /resume while it was read: those turns are of another conversation.
        if (self.context.session_id or "") != sid:
            return
        if not turns:
            await self._write_system("No turn of this conversation is kept yet.")
            return
        # 2. The window; the chat below stays as it is.
        heading = f"Activity · {len(turns)} turn{'s' if len(turns) != 1 else ''}"
        await self._window(PanelScreen(heading, {"Activity": rows}))

    @work(exclusive=True, group="agent")
    async def _stop_task(self, running: list[BackgroundTask]) -> None:
        """The tasks still running as a list (same form as /mode): the one picked is stopped."""
        question = Question(
            record_id="tasks", text="Stop a background task (esc leaves them running)",
            header="Tasks", only_options=True,
            options=[(f"{task.type.value} {task.id}", self._first_line(task.name)) for task in running],
            values=[str(index) for index in range(len(running))],
        )
        picked = await self._pick(question)
        if not picked:
            return
        # Stopped with no turn: the harness tells the model with the next message.
        task = running[int(picked)]
        try:
            await self.server.stop_task(self.talk, task.type, task.id)
        except Exception as error:  # noqa: BLE001 — a failed stop must not kill the UI
            await self._write_system(f"Task {task.id} could not be stopped: {error}", style=ERROR)
            return
        await self._write_system(self.STOPPED, style=SUCCESS)

    @staticmethod
    def _ago(seconds: float) -> str:
        """How long ago, in a few characters: ``45s ago``, ``12m ago``, ``3h ago``."""
        if seconds < 60:
            return f"{int(seconds)}s ago"
        if seconds < 3600:
            return f"{int(seconds // 60)}m ago"
        return f"{int(seconds // 3600)}h ago"

    def _info(self) -> InfoPanel:
        return self.query_one("#info", InfoPanel)

    def _show(self, title: str, body: Text) -> None:
        """A command's output in a panel above the composer, not in the transcript."""
        self._info().show(title, body)

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """A click on the slash menu: commands run, skills wait for their task."""
        if event.option_list is not self._menu():
            return
        command, _, kind = self._menu().entries[event.option_index]
        prompt = self.query_one("#prompt", TextArea)
        self._close_menu()
        if kind == "command":
            prompt.text = ""
            await self._run_command(command)
        else:
            prompt.text = command + " "
            prompt.move_cursor(prompt.document.end)
        prompt.focus()

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if self._request_future is not None and not self._request_future.done():
            label = str(event.button.label)
            self._request_future.set_result(re.sub(r"^\d+\.\s+", "", label))

    # -------- SUBAGENTS -----------------------------------------------------------
    @staticmethod
    def _approval_card(record: ToolCallRecord) -> Text:
        """What the approval card says: the call as its block shows it, and
        why the harness asks."""
        return ToolBlock.approval(record.tool_name, record.parameters, record.approval_reason)

    def _expand_file_mentions(self, value: str) -> str:
        """Attach readable workspace files referenced as ``@relative/path``."""
        if not self._is_local:
            return value
        root = self.workspace_root
        attachments: list[str] = []
        for mention in re.findall(r"(?<!\w)@([\w./-]+)", value):
            candidate = (root / mention).resolve()
            if not candidate.is_file() or root not in candidate.parents:
                continue
            try:
                content = candidate.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            attachments.append(f"\n\n--- {mention} ---\n\n{content}")
        return value + "".join(attachments)

    # -------- STREAM RENDERING -----------------------------------------------------------
    async def _finish_thinking(self) -> None:
        if self._thinking is not None:
            self._thinking.finish()
            self._thinking = None

    async def _finish_assistant(self) -> None:
        await self._finish_thinking()
        if self._assistant is not None:
            await self._assistant.finish()
            self._assistant = None

    async def _write_thinking(self, chunk: str) -> None:
        if self._thinking is None:
            block = ThinkingBlock()
            block.display = self.show_thinking
            self._thinking = block
            await self._mount(block)
        self._thinking.append(chunk)
        self._turn_tokens += default_counter().count_text(chunk)
        self._follow()

    async def _write_assistant_chunk(self, chunk: str) -> None:
        # Models often stream a bare "\n\n" before a tool call; that alone
        # would mount an empty answer block (a blank gap in the transcript).
        if self._assistant is None and not chunk.strip():
            return
        await self._finish_thinking()
        if self._assistant is None:
            self._assistant = AssistantBlock()
            await self._mount(self._assistant)
        await self._assistant.write(chunk)
        self._turn_tokens += default_counter().count_text(chunk)
        self._follow()

    async def _write_event(self, event: CoreEvent) -> None:
        """Draw one event of the run."""
        # 1. The model: retries, calls and answers.
        if isinstance(event, ModelStreamChunkEvent):
            self._retry = None
            if event.thinking:
                await self._write_thinking(event.thinking)
            if event.chunk and not event.is_final:
                await self._write_assistant_chunk(event.chunk)
            # What the model writes in a tool call is not drawn, only counted.
            if event.writing:
                self._turn_tokens += default_counter().count_text(event.writing)
            return
        if isinstance(event, ModelRetryEvent):
            await self._write_system(
                f"Model call failed ({event.reason}); retrying in {event.delay:.0f}s "
                f"(attempt {event.attempt + 1} of {event.max_attempts})."
            )
            self._retry = event
            self._refresh_status()
            return
        if isinstance(event, ModelResponseEvent) and self._retry is not None:
            self._retry = None
            self._refresh_status()
        if isinstance(event, ModelCallEvent):
            await self._finish_assistant()
            self._refresh_usage()
            return
        if isinstance(event, ModelResponseEvent):
            if event.usage is not None:
                self._tokens_input += event.usage.tokens_input
                self._tokens_output += event.usage.tokens_output
                self._tokens_cached += event.usage.tokens_cached
                self._refresh_usage()
            if event.response and self._assistant is None:
                await self._write_assistant_chunk(event.response)
            await self._finish_assistant()
            return
        # 2. The tools: their blocks, the list of todos and approvals. What a
        #    subagent does is kept with it, never drawn as the agent's own.
        if isinstance(event, SubagentEvent):
            subagent = self._subagents.get(event.tool_call_id)
            if subagent is not None:
                subagent.take(event.event)
                self._refresh_subagents()
            # What a subagent spends is the turn's too; its window is its own, not the context's.
            inner = event.event
            if isinstance(inner, ModelResponseEvent) and inner.usage is not None:
                self._tokens_input += inner.usage.tokens_input
                self._tokens_output += inner.usage.tokens_output
                self._tokens_cached += inner.usage.tokens_cached
                self._refresh_usage()
            return
        if isinstance(event, (ToolCallEvent, ToolApprovalEvent, ToolCallResponseEvent, TodosEvent)):
            await self._write_tool_event(event)
            return
        # 3. Compaction, and everything else as one line.
        if isinstance(event, CompactionStartEvent):
            await self._finish_assistant()
            self._compacting = CompactionBlock(event.strategy)
            await self._mount(self._compacting)
            return
        if isinstance(event, CompactionEvent):
            await self._render_compaction(event)
            return
        # Said in each turn that goes on without it.
        if isinstance(event, (ConnectionErrorEvent, QuotaWarningEvent)):
            await self._write_system(event.text, WARNING)
            return
        # A background task ended: said always, with how it ended.
        if isinstance(event, LoopNoticeEvent) and event.message.startswith(_TASK_NOTE):
            await self._mount(NoteLine(self._task_result(event.message)))
            return
        if isinstance(event, LoopNoticeEvent) and event.message.startswith(_MCP_NOTE):
            # With what the task said below it; a note that is one line stays a line.
            if "\n" in event.message.strip():
                await self._mount(TaskNoteBlock(event.message))
            else:
                await self._mount(NoteLine(f"○ {event.message.strip()}", style=SYSTEM))
            return
        # The iteration is not a line: Done counts the model calls, with their limit in verbose.
        if isinstance(event, ReasoningIterationEvent):
            self._max_iterations = event.max_iterations
            return
        etype = event.event_type
        if etype in _NEVER_SHOWN:
            return
        # A command runs without having asked: the key that lets it go is offered.
        if isinstance(event, ToolAutoApprovalEvent) and not self.verbose:
            await self._offer_send(event.tool_call_id)
        if not self.verbose:
            return
        line = event_line(event)
        note = NoteLine(line)
        await self._mount(note)
        if isinstance(event, ToolAutoApprovalEvent):
            self._approved[event.tool_call_id] = (note, line)
            await self._offer_send(event.tool_call_id)

    @classmethod
    def _task_result(cls, message: str) -> Text:
        """The harness's note of a background task as one line: which task,
        how it ended and its command. What comes below is the agent's answer to it."""
        note, _, rest = message.partition("\n")
        note = note.rstrip(".")
        head, found, state = note.partition(": ")
        line = Text("○ ", style=SYSTEM)
        line.append(f"{head} result: {state}" if found else note, style=f"italic {SYSTEM}")
        if rest.startswith("Command: "):
            line.append(f" · {cls._first_line(rest.removeprefix('Command: '))}", style=DIM)
        return line

    async def _end_offer(self, call_id: str) -> tuple[NoteLine, Text] | None:
        """The call is over: its line no longer offers the key. A line that
        only said it was running goes; the approval's one is given back."""
        approved = self._approved.pop(call_id, None)
        if approved is None:
            return None
        if call_id in self._own_lines:
            self._own_lines.discard(call_id)
            await approved[0].remove()
            return None
        approved[0].update(approved[1])
        return approved

    async def _offer_send(self, call_id: str) -> None:
        """A command the turn waits for can go to the background: the key is
        offered once, on the line of its approval or on one of its own."""
        block = self._tools.get(call_id)
        if block is None or not block.can_send:
            return
        if call_id not in self._approved:
            line = self._system_line(f"{block.tool_name}: running")
            note = NoteLine(line)
            await self._mount(note)
            self._approved[call_id] = (note, line)
            self._own_lines.add(call_id)
        note, line = self._approved[call_id]
        note.update(line.copy().append_text(ToolBlock.send_hint()))

    async def _write_tool_event(
        self, event: ToolCallEvent | ToolApprovalEvent | ToolCallResponseEvent | TodosEvent
    ) -> None:
        """A tool call starts, waits for approval, or ends."""
        # 1. A call starts; one paused for approval comes again when it runs.
        if isinstance(event, ToolCallEvent):
            await self._finish_assistant()
            if event.tool_name == _ASK_USER:
                return
            if event.tool_name == _WRITE_TODOS:
                self._todo_call_ids.add(event.tool_call_id)
                return
            # A subagent: a block like any tool's, that opens to its steps.
            if event.tool_name == _SPAWN:
                if event.tool_call_id not in self._subagents:
                    subagent = Subagent(
                        str(event.parameters.get("task") or ""), str(event.parameters.get("description") or ""),
                    )
                    self._subagents[event.tool_call_id] = subagent
                    # One block for all the subagents of the turn.
                    block = self._subagents_block
                    if block is None or not block.is_attached or block.parent is not self._rail:
                        block = self._subagents_block = SubagentsBlock()
                        self._subagents_blocks.append(block)
                        await self._mount(block)
                    await block.add(subagent, event.tool_call_id)
                    self._refresh_subagents()
                return
            if event.tool_call_id in self._tools:
                self._tools[event.tool_call_id].set_waiting(False)
                await self._offer_send(event.tool_call_id)
                return
            block = ToolBlock(event.tool_name, event.parameters)
            await self._mount(block)
            self._tools[event.tool_call_id] = block
            # Approved before its block was drawn (a resumed conversation): it runs now.
            if event.tool_call_id in self._approved:
                await self._offer_send(event.tool_call_id)
            return
        # 2. It waits for the user.
        if isinstance(event, ToolApprovalEvent):
            waiting = self._tools.get(event.tool_call_id)
            if waiting is not None:
                waiting.set_waiting(True)
            return
        # 3. The list of todos changed.
        if isinstance(event, TodosEvent):
            await self._render_todos(event.todos)
            return
        # 4. It ended: its block shows how.
        if event.tool_call_id in self._todo_call_ids:
            self._todo_call_ids.discard(event.tool_call_id)
            result = event.tool_result
            if result is not None and not result.success:
                await self._write_system(f"{_WRITE_TODOS} failed: {result.error}", style=ERROR)
            return
        subagent = self._subagents.get(event.tool_call_id)
        if subagent is not None:
            result = event.tool_result
            if result is not None and result.metadata.get("background"):
                subagent.sent = result.metadata["background"]
            elif subagent.running:
                subagent.finish(result)
            self._refresh_subagents()
            return
        block = self._tools.pop(event.tool_call_id, None)
        if block is not None:
            block.complete(event.tool_result)
        # 5. A command was left running: one line says so, with its number.
        result = event.tool_result
        started = result.metadata.get("task_id") if result is not None and result.success else None
        approved = await self._end_offer(event.tool_call_id)
        if started is not None:
            # On the line of its approval when it was asked, else on its own.
            line = Text("○ ", style=SYSTEM) if approved is None else approved[1].copy()
            if approved is not None:
                line.append(" · ", style=DIM)
            word = "Background" if approved is None else "background"
            line.append(f"{word} task {started} started", style=SYSTEM)
            line.append(" · /tasks lists them", style=DIM)
            if approved is None:
                await self._mount(NoteLine(line))
            else:
                approved[0].update(line)
            self._refresh_usage()

    def _close_finished_blocks(self) -> None:
        """Blocks whose calls were closed without an event (the user wrote
        instead of answering, a compaction dropped them) show how they ended."""
        records = self.context.tool_state.records
        for call_id, block in list(self._tools.items()):
            record = records.get(call_id)
            if record is None or record.is_consumed:
                block.complete(record.result if record is not None else None)
                del self._tools[call_id]

    async def _render_compaction(self, event: CompactionEvent) -> None:
        """The line a compaction ends as: what it kept and the tokens before and
        after; its body is the summary. One that took nothing out leaves no line."""
        await self._finish_assistant()
        block, self._compacting = self._compacting, None
        if not event.changed:
            if block is not None:
                await block.remove()
            return
        # A session told from its middle has no block waiting: one is made now.
        if block is None:
            block = CompactionBlock(event.strategy)
            await self._mount(block)
        block.finish(event)
        self._refresh_usage()

    async def _render_todos(self, todos: list[Todo]) -> None:
        """Each update is a TodoBlock; consecutive updates with nothing in
        between refresh the same block, older ones fold to one line."""
        if not todos:
            return
        await self._finish_assistant()
        children = (self._rail or self._transcript()).children
        if self._todos is not None and children and children[-1] is self._todos:
            self._todos.update_todos(todos)
            return
        if self._todos is not None:
            self._todos.collapse()
        self._todos = TodoBlock(todos)
        await self._mount(self._todos)

    async def _write_turn_summary(self, done: Sent) -> None:
        """One line per turn: outcome, time, why it ended and what it cost, as
        the server told it. An answer the harness gave in the model's place is shown first."""
        await self._finish_assistant()
        reason, calls = str(done["finish_reason"]), int(done["model_calls"])
        # 1. A hook ended the turn with an answer of its own: nothing streamed it.
        if done["by_harness"] and str(done["text"]).strip():
            block = AssistantBlock()
            await self._mount(block)
            await block.write(str(done["text"]))
            await block.finish()
        # 2. The line.
        elapsed = int(time.monotonic() - (self._turn_started_at or time.monotonic()))
        if reason == "stop":
            line = Text(f"● Done in {elapsed}s", style=f"bold {SUCCESS}")
        else:
            color = ERROR if reason in ("error", "cancelled") else WARNING
            line = Text(f"■ Stopped after {elapsed}s", style=f"bold {color}")
            line.append(f" · {reason.replace('_', ' ')}", style=MUTED)
        limit = f" of {self._max_iterations}" if self.verbose and self._max_iterations else ""
        line.append(f" · {calls} model call{'s' if calls != 1 else ''}{limit}", style=MUTED)
        if done["compactions"]:
            line.append(f" · compacted {done['compactions']}x", style=MUTED)
        if reason == "length":
            line.append(
                " · the model's reply hit its output limit: ask for smaller steps", style=MUTED,
            )
        # 3. The turn's rail ended with its last block: the line goes under it.
        closed = NoteLine(line)
        closed.styles.margin = (1, 0, 0, 0)
        await self._mount(closed, on_rail=False)
        # 4. The conversation is near its maximum length, or at it.
        if done["compactions"] and done["compactions_left"] == 1:
            await self._write_system(self.NEAR_FULL, style=WARNING)
        elif done["compactions"] and done["compactions_left"] == 0:
            await self._write_system(AgentServer.FULL, style=WARNING)
        self._summary = (closed, line)

    # -------- APPROVALS AND QUESTIONS -------------------------------------------------
    async def _resolve_requests(self) -> str | None:
        """Ask separately for every call that waits; never approve a batch.
        A text that is no option is a new message: it is returned and the
        calls still open are closed by the agent."""
        ctx = self.context
        open_calls = [r for r in ctx.tool_state.records.values() if not r.is_consumed]
        kept: list[str] = []  # rules kept with "always" in this batch
        # 1. Approvals, one by one.
        for record in [r for r in open_calls if r.is_pending_approval]:
            name = record.tool_name
            # A rule kept earlier in this batch may already cover this call.
            if kept and Permissions(rules={"allow": kept}).decide(name, record.parameters).action is Action.ALLOW:
                await self.server.approve(self.talk, record.id, True)
                await self._write_system(f"{name}: approved (always allowed)", style=SUCCESS)
                continue
            answer = await self._ask_approval(record)
            if answer is None or isinstance(answer, str):
                return answer
            await self._apply_approval(record, answer, kept)
        # 2. Questions, all in one form.
        asked = [r for r in open_calls if r.is_awaiting_input]
        questions = [question for record in asked for question in self._questions(record)]
        if questions:
            answers = await self._ask_form(questions)
            for record in asked:
                given = answers.get(record.id, {})
                if record.tool_name != _WRITE_TODOS:
                    self.server.answer(self.talk, record.id, given)
                    continue
                # A plan: accepted, or not, with what the user typed instead.
                said = next(iter(given.values()), None)
                comment = None if said in (None, *_PLAN_OPTIONS) else str(said)
                self.server.answer(
                    self.talk, record.id, accept=said == _PLAN_OPTIONS[0], comment=comment
                )
                if said == _PLAN_OPTIONS[0]:
                    await self._render_todos(ctx.todos)
        return None

    async def _ask_approval(self, record: ToolCallRecord) -> int | str | None:
        """The option picked (0 once, 1 always, 2 deny), or a new message."""
        # 1. "Always" only when a rule can be kept and is not a dangerous call.
        keep = Permissions(self.agent.policy.policy).can_be_kept(
            record.tool_name, record.parameters
        )
        rule = ", ".join(Permissions(self.agent.policy.policy).rules_for(record.tool_name, record.parameters))
        # A long exact command is already on screen: the option only says so.
        if len(rule) > self.RULE_WIDTH or "\n" in rule:
            rule = "this exact command"
        options = ["Yes, allow once"]
        if keep:
            options.append(f"Yes, always allow {rule}")
        options.append("No, deny")
        labeled = [f"{n}. {option}" for n, option in enumerate(options, start=1)]
        # 2. Ask until the answer is an option or a message.
        while True:
            answer = (await self._request(
                "", labeled, prompt_card=self._approval_card(record),
            )).strip()
            low = answer.lower()
            if low in {options[0].lower(), "allow once", "yes", "y", "1"}:
                return 0
            if keep and low in {options[1].lower(), "always", "a", "2"}:
                return 1
            if low in {options[-1].lower(), "deny", "no", "n", str(len(options))}:
                return 2
            if answer.isdigit():
                await self._write_system(f"Answer a number from 1 to {len(options)}.")
                continue
            await self._write_user(answer)
            return self._expand_file_mentions(answer)

    async def _apply_approval(self, record: ToolCallRecord, answer: int, kept: list[str]) -> None:
        """Approve or reject ``record`` as picked, and say it."""
        name = record.tool_name
        if answer == 2:
            await self.server.approve(self.talk, record.id, False)
            await self._write_system(f"{name}: denied", style=ERROR)
            return
        always = answer == 1
        try:
            saved = await self.server.approve(self.talk, record.id, True, always=always)
        except Exception as error:  # noqa: BLE001 — the rule could not be kept
            await self._write_system(f"{name}: approved once; the rule was not kept: {error}",
                                     style=WARNING)
            return
        if not always:
            # Kept: a command sent to the background says so on this same line.
            line = self._system_line(f"{name}: approved once", SUCCESS)
            note = NoteLine(line)
            self._approved[record.id] = (note, line)
            await self._mount(note)
            return
        kept.extend(Permissions(self.agent.policy.policy).rules_for(name, record.parameters))
        # The rule is the user's now: saved with the rest of what they chose.
        if saved and (failed := self._save_permissions()):
            await self._write_system(failed, style=WARNING)
        # The rule itself is not shown: it is as long as the command.
        where = "change it in /settings" if saved else "for this call only"
        line = self._system_line(f"{name}: always allowed · {where}", SUCCESS)
        note = NoteLine(line)
        self._approved[record.id] = (note, line)
        await self._mount(note)

    @staticmethod
    def _questions(record: ToolCallRecord) -> list[Question]:
        """Every question of a waiting call, read from the call itself. A
        plan that waits is one question: accept it or not."""
        if record.tool_name == _WRITE_TODOS:
            todos = t.cast("list[dict[str, str]]", record.parameters.get("todos") or [])
            steps = "\n".join(f"{n}. {todo['content']}" for n, todo in enumerate(todos, 1))
            options = [(_PLAN_OPTIONS[0], "Start working on it."),
                       (_PLAN_OPTIONS[1], "Or type what you would change.")]
            return [Question(
                record.id, f"Accept this plan?\n{steps}", options, list(_PLAN_OPTIONS), "Plan",
            )]
        questions: list[Question] = []
        for item in t.cast("list[dict[str, t.Any]]", record.parameters.get("questions") or []):
            options = t.cast("list[dict[str, str]]", item.get("options") or [])
            questions.append(Question(
                record.id, item["question"],
                [(o["label"], o.get("description", "")) for o in options],
                [o["label"] for o in options],
                item.get("header"),
                bool(options and item.get("multi_select")),
            ))
        return questions

    # -------- SESSIONS -----------------------------------------------------------
    def _start_line(self) -> Text:
        """One line under the banner: the session, the MCP servers and
        where the files are. The details are in /session and /mcp."""
        line = Text("○ ", style=SYSTEM)
        line.append(f"session {self.context.session_id}", style=TEXT)
        servers = [server.server_id for server in self.agent.mcp]
        if servers:
            line.append(" · mcp ", style=DIM)
            line.append(", ".join(servers), style=TEXT)
        if self.agent.sandbox is not None and not self._is_local:
            line.append(" · remote sandbox", style=DIM)
        return line

    def _session_line(self) -> str:
        sid = self.context.session_id
        return f"Session {sid} · saved after every turn · resume it with /resume or --session {sid}"

    async def _is_saved(self, session_id: str) -> bool:
        """Asked of the store by its id: the list of sessions gives only the newest."""
        return await self.store.load(self.user_id, session_id) is not None

    async def _open_session_on_start(self) -> None:
        """Open in the server the conversation of this start: the one asked
        for when it is saved, else a new one."""
        sid = self._resume_id
        try:
            saved = sid is not None and await self._is_saved(sid)
            self.talk = await self.server.open(str(self.context.session_id))
        except Exception as error:  # noqa: BLE001 — the store failed: a new one, not saved yet
            await self._write_system(f"Could not load session {sid}: {error}", style=ERROR)
            self._hear()
            return
        self.context = self.talk.ctx
        # Heard from now and drawn after the replay: what a task that ends meanwhile
        # starts is not lost. Calls that waited when it was left are told first.
        await self._hear_held()
        try:
            if saved:
                await self._replay(self.context)
                await self._write_system(f"Resumed session {sid}.")
                self._refresh_workspace()
            elif sid is not None:
                await self._write_system(f"No saved session {sid}: starting a new one with that id.")
        finally:
            self._free.set()

    async def _switch_to(self, session_id: str, note: str) -> None:
        """Show that conversation as the current one: clear and redraw it,
        say ``note``, and follow it. The one left is watched no more."""
        # 1. A turn began meanwhile (a background task ended): it is not left half drawn.
        if self.talk.busy:
            await self._write_system(self.TURN_RUNS.format(command="that"))
            return
        # 2. The one asked for is opened first: if it cannot be, the current one stays.
        try:
            talk = await self.server.open(session_id)
        except Exception as error:  # noqa: BLE001 — the store failed: nothing is switched
            await self._write_system(f"Could not open session {session_id}: {error}", style=ERROR)
            return
        # The one asked for is the one open: leaving it would stop its watch for good.
        if talk is self.talk:
            await self._write_system(f"Session {session_id} is the one open now.")
            return
        self._stop_hearing()
        self.server.leave(self.talk)
        # 3. The panel follows the session's folder: a file of the last one, open or
        #    on its way, and its list to pick from go before anything is awaited.
        self._close_preview()
        self.query_one("#workspace-files", WorkspaceTree).clear()
        self.talk, self.context = talk, talk.ctx
        # 4. Heard from now and drawn after the replay: nothing it tells meanwhile is lost.
        await self._hear_held()
        try:
            self._compacting = None
            await self._transcript().remove_children()
            self._rail = self._summary = None
            self._tools.clear()
            self._todos = None
            self._forget_subagents()
            await self._replay(self.context)
            self._refresh_usage()
            self._refresh_workspace()
            await self._write_system(note)
        finally:
            self._free.set()

    NEAR_FULL: t.ClassVar[str] = (
        "This conversation is near its maximum length: one more compaction ends it. "
        "Start a new session soon (/new)."
    )
    REPLAY_TURNS: t.ClassVar[int] = 60  # turns of a saved conversation drawn again

    @classmethod
    def _last_turns(cls, messages: list[Message]) -> tuple[list[Message], int]:
        """The last turns of ``messages`` and how many earlier ones are left
        out. A turn begins at a message the user wrote."""
        starts = [
            n for n, message in enumerate(messages)
            if message.role == "user" and message.source != HARNESS_SOURCE
        ]
        left_out = max(0, len(starts) - cls.REPLAY_TURNS)
        return (messages[starts[left_out]:] if left_out else messages), left_out

    async def _replay(self, ctx: RunContext) -> None:
        """Redraw a saved conversation from its messages (no model calls):
        the whole of it as the server keeps it, not only the model's window."""
        # 1. The last turns; the summary only when the store kept nothing before the window.
        whole = await self.server.history(self.talk)
        messages, left_out = self._last_turns(whole)
        if left_out:
            await self._write_system(f"{left_out} earlier turn{'s' if left_out != 1 else ''} not shown.")
        elif ctx.summary is not None and len(whole) <= len(ctx.messages):
            block = PastSummaryBlock(ctx.summary.text())
            await self._mount(block)
            block.collapse()
        # 2. What the agent said after each message of the user is drawn on a rail.
        self._in_turn = True
        try:
            for message in messages:
                if message.source == HARNESS_SOURCE or message.role in ("system", "tool"):
                    continue
                if message.role == "user":
                    await self._mount(UserBlock(message.text()))
                elif isinstance(message, AssistantMessage):
                    if message.text().strip():
                        block = AssistantBlock()
                        await self._mount(block)
                        await block.write(message.text())
                        await block.finish()
                    for call in message.tool_calls:
                        line = Text("● ", style=PRIMARY)
                        line.append("Bash" if call.tool_name == BASH else call.tool_name,
                                    style=f"bold {TEXT}")
                        line.append(f"  {tool_summary(call.tool_name, call.parameters)}", style=DIM)
                        await self._mount(NoteLine(line))
        finally:
            self._in_turn, self._rail = False, None
        if ctx.todos:
            self._todos = TodoBlock(ctx.todos)
            await self._mount(self._todos)

    @work(exclusive=True, group="agent")
    async def _resume_picker(self, session_id: str | None) -> None:
        """``/resume [id]``: pick a saved session (same form as ask_user)."""
        if session_id is None:
            sessions = [s for s in await self.server.sessions()
                        if s.session_id != self.context.session_id]
            if not sessions:
                await self._write_system("No other saved conversations yet.")
                return
            question = Question(
                record_id="resume", text="Conversations", header="Resume", only_options=True,
                options=[(s.title or "(untitled)", self._session_detail(s)) for s in sessions],
                values=[s.session_id for s in sessions],
            )
            self._hold()
            self._busy, self._interrupting = True, False
            try:
                answers = (await self._ask_form([question])).get("resume", {})
            except asyncio.CancelledError:
                # esc cancels the wait; anything else (app exit) must propagate.
                if not self._interrupting:
                    raise
                await self._write_system("Resume cancelled.")
                return
            finally:
                self._busy, self._interrupting = False, False
                self._free.set()
                self._refresh_status()
            session_id = str(answers.get(question.text) or "").strip()
        if not session_id or not await self._is_saved(session_id):
            await self._write_system(f"No saved session {session_id!r}.", style=ERROR)
            return
        await self._switch_to(session_id, f"Resumed session {session_id}.")

    @staticmethod
    def _session_detail(info: SessionInfo) -> str:
        detail = f"{time_ago(info.updated_at)} · {info.message_count} msgs"
        if info.compactions:
            detail += f" · {info.compactions} compaction{'s' if info.compactions > 1 else ''}"
        return detail

    async def _draw_interrupted(self) -> None:
        """The turn was stopped: the server closed its calls and told the
        model; here what was being drawn is closed."""
        await self._finish_assistant()
        for call_id, block in self._tools.items():
            block.complete(None)
            await self._end_offer(call_id)
        self._tools.clear()
        for subagent in self._subagents.values():
            if subagent.running and not subagent.sent:
                subagent.finish(None)
        self._refresh_subagents()
        await self._write_system(
            "Interrupted · what ran so far stays in the conversation.", style=WARNING,
        )

    @work(exclusive=True, group="shell")
    async def _run_shell(self, command: str) -> None:
        """Run a command entered with ``!`` in the session's workspace."""
        if not command:
            await self._write_system("Shell command is empty.")
            self._busy = False
            self._refresh_status()
            return
        self._busy = True
        block = ToolBlock(BASH, {"command": command, "description": "Your command"})
        await self._mount(block)
        self._tools["__shell__"] = block
        started = datetime.now(UTC)
        try:
            result = await self._shell(command)
            result = result.model_copy(update={"started_at": started, "completed_at": datetime.now(UTC)})
            self._tools.pop("__shell__", None)
            block.complete(result)
            block.set_expanded()
        except Exception as error:  # noqa: BLE001 — shown in the block
            self._tools.pop("__shell__", None)
            block.complete(ToolResult(success=False, error=str(error), tool_call_id="shell"))
        finally:
            self._busy = False
            self._refresh_status()
            self.query_one("#prompt", TextArea).focus()

    async def _shell(self, command: str) -> ToolResult:
        """``command`` in the agent's sandbox, in the session's folder; on
        this computer when the agent has no sandbox."""
        box = self._box()
        # 1. In the sandbox, from the session's folder.
        if box is not None:
            await box.prepare()
            folder = box.session_paths(self.context.session_id or self.context.run_id)["workspace"]
            script = f"mkdir -p {shlex.quote(folder)} && cd {shlex.quote(folder)} && {command}"
            ran = await box.execute_command(script, timeout=_SHELL_TIMEOUT)
            output = {"stdout": ran.stdout, "stderr": ran.stderr, "exit_code": ran.exit_code}
            return ToolResult.success_result("shell", output)
        # 2. Without one, here.
        process = await asyncio.create_subprocess_shell(
            command, cwd=str(self.workspace_root),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        try:
            out, _ = await asyncio.wait_for(process.communicate(), _SHELL_TIMEOUT)
        except (TimeoutError, asyncio.CancelledError):
            process.kill()  # nothing stays running after the CLI gave up on it
            raise
        output = {"stdout": out.decode(errors="replace"), "exit_code": process.returncode}
        return ToolResult.success_result("shell", output)

    async def _ask_form(self, questions: list[Question]) -> dict[str, dict[str, str | list[str]]]:
        """All pending questions in one form; the prompt drives it (↑↓ ←→
        enter) and still takes a free-text answer."""
        await self._finish_assistant()
        self._close_menu()
        prompt = self.query_one("#prompt", PromptEditor)
        form = QuestionForm(questions)
        await self._mount(form)
        self._form = form
        prompt.menu_open = prompt.tabs_open = True
        prompt.placeholder = self._form_placeholder()
        self._request_future = asyncio.get_running_loop().create_future()
        self._waiting = True
        self._refresh_status()
        self._transcript().scroll_to_widget(form, animate=False)
        prompt.focus()
        try:
            await self._request_future
            return form.result()
        except asyncio.CancelledError:
            form.cancel()
            raise
        finally:
            self._request_future = None
            self._form = None
            self._waiting = False
            prompt.menu_open = prompt.tabs_open = False
            prompt.placeholder = PLACEHOLDER
            self._refresh_status()

    async def _request(
        self,
        label: str,
        options: list[str] | None = None,
        *,
        prompt_card: Text | None = None,
    ) -> str:
        """Keep the composer usable while the agent waits for a human."""
        await self._finish_assistant()
        if label:
            await self._write_system(label)
        card = self.query_one("#request-card", Vertical)
        input_widget = self.query_one("#prompt", TextArea)
        input_widget.placeholder = APPROVAL_PLACEHOLDER
        self._request_future = asyncio.get_running_loop().create_future()
        self._waiting = True
        self._refresh_status()
        detail = self.query_one("#request-detail", Static)
        decisions = self.query_one("#decisions", Vertical)
        await decisions.remove_children()
        detail.update(prompt_card or Text(label, style="bold"))
        card.display = bool(prompt_card or options)
        if options:
            await decisions.mount(*(Button(option) for option in options))
            decisions.display = True
        input_widget.focus()
        try:
            return await self._request_future
        finally:
            self._request_future = None
            self._waiting = False
            card.display = False
            detail.update("")
            decisions.display = False
            await decisions.remove_children()
            self._refresh_status()
            input_widget.placeholder = PLACEHOLDER


async def run_cli(
    agent: Agent,
    *,
    show_thinking: bool = True,
    store: CoreSessionStore | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    deps: t.Mapping[str, t.Any] | None = None,
    secrets: t.Mapping[str, str | None] | None = None,
) -> None:
    """Run the Textual interface for an already configured agent.

    The CLI is what the user sees: an ``AgentServer`` in this same process
    runs the agent, saves the conversations and watches the background tasks,
    and ``/resume`` (or ``session_id``) continues a saved one. Without a
    ``store`` they are kept in a SQLite file of the agent in the user's folder
    (``AgentServer.own_store``). ``show_thinking`` sets the initial state;
    ctrl+t or /thinking toggles it. ``deps`` and ``secrets`` are those of
    ``agent.run``, for every turn. The agent is closed when the CLI ends.
    """
    # 1. No store given: the agent's own file in the user's folder, closed with the CLI.
    own = None
    if store is None:
        store = own = AgentServer.own_store(agent.name)
    # 2. The server runs the agent for the CLI, in this process: it keeps the spans too.
    served = AgentServer(agent, store, user_id or "user", deps=deps, secrets=secrets)
    served.start()
    app = MaxAIApp(
        agent, show_thinking=show_thinking, user_id=user_id, session_id=session_id, server=served,
    )
    # 3. The interface, until the user leaves it. Saved permissions that cannot be
    #    read: it does not start, or the agent would run without the user's denials.
    try:
        if app.permissions_error:
            print(f"{app.permissions_error}\nCorrect the file or delete it, then start again.")
        else:
            await app.run_async()
    finally:
        # The server closes the agent and writes the spans that still wait.
        await served.close()
        if own is not None:
            await own.disconnect()


def cli(
    agent: Agent,
    *,
    show_thinking: bool = True,
    store: CoreSessionStore | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    deps: t.Mapping[str, t.Any] | None = None,
    secrets: t.Mapping[str, str | None] | None = None,
) -> None:
    """``run_cli`` for a plain script: ``cli(agent)``, with no ``await`` to write."""
    asyncio.run(run_cli(
        agent, show_thinking=show_thinking, store=store, user_id=user_id, session_id=session_id,
        deps=deps, secrets=secrets,
    ))


class HelpScreen(ModalScreen[None]):
    """/help in a window of its own over the chat, as opencode opens its dialogs."""

    DEFAULT_CSS = f"""
    HelpScreen {{ align: center middle; background: {BACKGROUND} 60%; }}
    HelpScreen > VerticalScroll {{
        width: 104; height: auto; max-height: 90%; padding: 1 2; background: {PANEL};
        border: round {PRIMARY}; border-title-color: {TEXT}; border-title-style: bold;
        border-subtitle-color: {MUTED}; scrollbar-size: 1 1; scrollbar-background: {PANEL};
        scrollbar-color: {ELEMENT};
    }}
    """

    def __init__(self, body: Text) -> None:
        super().__init__()
        self.body = body

    def compose(self) -> ComposeResult:
        with VerticalScroll() as box:
            box.border_title = "Help"
            box.border_subtitle = "esc close"
            yield Static(self.body)
