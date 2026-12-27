"""The subagents the agent started (``spawn_agent``): a block in the chat that
opens to its steps, a bar over the prompt that stays while the chat moves,
and a window with all of them. Kept in memory only: a conversation opened again shows what a
subagent answered, not its steps."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from rich.style import Style
from rich.text import Text
from textual import events, on
from textual.containers import Vertical
from textual.message import Message
from textual.widgets import Static

from ...capabilities.tools.spawn_agent import SpawnAgentTool
from ...core.event_type import CoreEvent, ModelResponseEvent, ToolCallEvent, ToolCallResponseEvent
from ...core.tool.display import result_text, tool_label, tool_summary
from ...types.tool_call import ToolResult
from .blocks import FoldBlock, _k  # pyright: ignore[reportPrivateUsage]
from .panel import Entry, Tabs
from .theme import DIM, ERROR, MUTED, PRIMARY, SUCCESS, TEXT

SPINNER = "○○●●"  # the same turn as a tool's block


@dataclass
class Step:
    """One tool call of a subagent."""

    title: str
    summary: str
    ok: bool | None = None  # None: still running
    note: str = ""  # why it did not run, in a word


@dataclass
class Subagent:
    """One subagent as the CLI knows it: its task, its steps so far and its answer."""

    TAB = "Agents"
    TASK_CHARS = 70  # of the task, in a line

    task: str
    title: str = ""  # what it does in a few words, as the model said it
    started: float = field(default_factory=time.monotonic)
    steps: dict[str, Step] = field(default_factory=dict[str, Step])
    sent: bool = False  # its turn did not wait for it: it goes on in the background
    ended: float | None = None
    ok: bool = True
    answer: str = ""
    tokens: int = 0  # in and out, of all its model calls
    calls: int = 0  # model calls it made: each one sends its prompt and tools again

    def take(self, event: CoreEvent) -> None:
        """Something the subagent did: its tool calls are kept, its tokens counted."""
        if isinstance(event, ModelResponseEvent) and event.usage is not None:
            self.tokens += event.usage.tokens_input + event.usage.tokens_output
            self.calls += 1
            return
        if isinstance(event, ToolCallEvent):
            self.steps[event.tool_call_id] = Step(
                tool_label(event.tool_name), tool_summary(event.tool_name, event.parameters)
            )
            return
        step = self.steps.get(event.tool_call_id) if isinstance(event, ToolCallResponseEvent) else None
        if step is None or not isinstance(event, ToolCallResponseEvent):
            return
        result = event.tool_result
        step.ok = result is not None and result.success
        if not step.ok:
            said = str(result.error or "") if result is not None else ""
            step.note = "denied" if "denied" in said.lower() or "nobody to ask" in said else "failed"

    def finish(self, result: ToolResult | None) -> None:
        """Its ``spawn_agent`` call ended: how, and what it answered."""
        self.ended = time.monotonic()
        self.ok = result is not None and result.success
        self.answer = result_text(result) if result is not None else "interrupted"
        # A step still open never ended: the subagent was stopped.
        for step in self.steps.values():
            if step.ok is None:
                step.ok, step.note = False, "stopped"

    @property
    def short(self) -> str:
        """Its title; the first line of its task when it has none."""
        return self.title.strip() or (self.task.strip().splitlines() or [""])[0]

    @property
    def state(self) -> str:
        """In a word: working, done, stopped (by the user) or did not finish."""
        if self.running:
            return "working in the background, its steps are not shown" if self.sent else "working"
        if self.ok:
            return "done"
        return "stopped" if SpawnAgentTool.STOPPED_BY_USER in self.answer else "did not finish"

    @property
    def running(self) -> bool:
        return self.ended is None

    @property
    def count(self) -> str:
        """``3 tools · 6s · 4 calls · 12.4k tokens``: the tokens are the sum of its calls."""
        seconds = int((self.ended or time.monotonic()) - self.started)
        tools = f"{len(self.steps)} tool{'' if len(self.steps) == 1 else 's'} · {seconds}s"
        if not self.tokens:
            return tools
        return f"{tools} · {self.calls} call{'' if self.calls == 1 else 's'} · {_k(self.tokens)} tokens"

    def dot(self, frame: int | None) -> Text:
        """Its circle; ``frame`` None: one that does not turn, for the window."""
        if self.running:
            turn = "○" if frame is None else SPINNER[frame % len(SPINNER)]
            return Text(turn + " ", style=f"bold {PRIMARY}")
        return Text("● ", style=f"bold {SUCCESS if self.ok else ERROR}")

    def header(self, frame: int) -> Text:
        """Its line under the turn's agents: what it was started for."""
        line = self.dot(frame)
        line.append(self.short[: self.TASK_CHARS], style=MUTED)
        return line

    def steps_text(self) -> Text:
        """Its tool calls so far, one a line, then how many and how long."""
        text = Text()
        for step in self.steps.values():
            color = PRIMARY if step.ok is None else SUCCESS if step.ok else ERROR
            text.append("○ " if step.ok is None else "● ", style=f"bold {color}")
            text.append(step.title, style=f"bold {TEXT}")
            text.append(f"  {step.summary}", style=MUTED)
            text.append(f"    {step.note}\n" if step.note else "\n", style=ERROR)
        text.append(f"{self.state} · {self.count}", style=DIM)
        return text

    def entry(self, call_id: str) -> Entry:
        """Its row in the window, and at the right its task, steps and answer.
        Enter on one that works stops it."""
        # The time first: tasks often begin alike, and the row is cut at its end.
        row = self.dot(None)
        row.append(f"{self.count.split(' · ')[1]:>4}  ", style=DIM)
        row.append(self.short, style=TEXT)
        detail = Text()
        detail.append("TASK\n", style=f"bold {DIM}")
        detail.append(self.task.strip() + "\n\n", style=TEXT)
        detail.append("STEPS\n", style=f"bold {DIM}")
        detail.append_text(self.steps_text())
        detail.append("\n\nANSWER\n", style=f"bold {DIM}")
        detail.append(self.answer.strip() or "(still working)", style=TEXT if self.answer else DIM)
        return Entry(row, detail, key=call_id if self.running else "")

    @staticmethod
    def bar(subagents: list[Subagent], frame: int) -> Text:
        """The line over the prompt: how many work and how many are done."""
        working = sum(subagent.running for subagent in subagents)
        done = len(subagents) - working
        line = Text(SPINNER[frame % len(SPINNER)] + " " if working else "● ", style=f"bold {PRIMARY}")
        parts = [f"{working} agent{'' if working == 1 else 's'} working"] if working else []
        if done:
            parts.append(f"{done} done" if working else f"{done} agent{'' if done == 1 else 's'} done")
        line.append(" · ".join(parts), style=f"bold {TEXT}" if working else MUTED)
        line.append("   click to see", style=DIM)
        return line

    @classmethod
    def tabs(cls, subagents: dict[str, Subagent]) -> Tabs:
        """The window's one tab; ``subagents`` by the call that started each."""
        return {cls.TAB: [subagent.entry(call_id) for call_id, subagent in subagents.items()]}


class SubagentBlock(FoldBlock):
    """One subagent under its turn's ``SubagentsBlock``: its task in a line. A
    click opens its steps below, which follow it while it works."""

    DEFAULT_CSS = f"""
    SubagentBlock {{ border: none; padding: 0; margin: 0; }}
    SubagentBlock:hover {{ border: none; }}
    SubagentBlock > .header {{ color: {MUTED}; text-wrap: nowrap; text-overflow: ellipsis; }}
    SubagentBlock > .body {{ padding: 0 0 0 2; }}
    """

    STOP = "■ stop"  # the button next to a subagent that works

    def __init__(self, subagent: Subagent, call_id: str = "") -> None:
        super().__init__()
        self.subagent = subagent
        self.call_id = call_id  # the spawn_agent call that started it: what ``stop`` names
        self.frame = 0
        self.add_class("-collapsed")

    def _header(self) -> Text:
        header = self._fold_hint(self.subagent.header(self.frame))
        # While it works: a button that stops it alone, as tool blocks have theirs.
        if self.subagent.running and self.call_id:
            click = Style.from_meta({"@click": f"app.stop_subagent({self.call_id!r})"})
            header.append("   ")
            header.append(self.STOP, style=Style(color=ERROR, dim=True, underline=False) + click)
        return header

    def _body(self) -> Text:
        return self.subagent.steps_text()

    @on(events.Click)
    def keep_click(self, event: events.Click) -> None:
        # FoldBlock's own handler folds it; here the click is only kept from
        # reaching the block of all the agents, which would fold them all.
        event.stop()
        # On its stop button it is only that: the block stays as it was.
        if event.style.meta.get("@click"):
            event.prevent_default()

    def tick(self, frame: int) -> None:
        """The circle turns; the steps are drawn again only when they changed."""
        self.frame = frame
        headers, bodies = self.query(".header"), self.query(".body")
        if not headers or not bodies:
            return
        headers.first(Static).update(self._header())
        body, steps = bodies.first(Static), self._body()
        if str(body.render()) != steps.plain:
            body.update(steps)


class SubagentsBlock(Vertical):
    """The subagents of one turn in the chat, at the level of any tool:
    ``● 3 agents``. A click opens one line for each, and each opens to its steps."""

    DEFAULT_CSS = f"""
    SubagentsBlock {{ height: auto; margin: 1 0 0 0; }}
    SubagentsBlock > .title {{ color: {MUTED}; }}
    SubagentsBlock > .agents {{ height: auto; padding: 0 0 0 2; }}
    SubagentsBlock.-collapsed > .agents {{ display: none; }}
    """

    def __init__(self) -> None:
        super().__init__(classes="-collapsed")
        self.blocks: list[SubagentBlock] = []
        self.frame = 0

    def compose(self):  # noqa: ANN201 — as textual's own
        yield Static(self._title(), classes="title")
        yield Vertical(classes="agents")

    async def add(self, subagent: Subagent, call_id: str) -> None:
        block = SubagentBlock(subagent, call_id)
        self.blocks.append(block)
        await self.query_one(".agents", Vertical).mount(block)
        self.tick(self.frame)

    def _title(self) -> Text:
        subagents = [block.subagent for block in self.blocks]
        working = sum(subagent.running for subagent in subagents)
        if working:
            title = Text(SPINNER[self.frame % len(SPINNER)] + " ", style=f"bold {PRIMARY}")
        else:
            title = Text("● ", style=f"bold {SUCCESS if all(subagent.ok for subagent in subagents) else ERROR}")
        title.append(f"{len(subagents)} agent{'' if len(subagents) == 1 else 's'}", style=f"bold {TEXT}")
        if working and len(subagents) > 1:
            title.append(f"  {working} working", style=MUTED)
        arrow = "▸ expand" if self.has_class("-collapsed") else "▾ collapse"
        title.append(f"   {arrow}", style="dim")
        return title

    def tick(self, frame: int) -> None:
        self.frame = frame
        titles = self.query(".title")
        if titles:
            titles.first(Static).update(self._title())
        for block in self.blocks:
            if block.is_attached:
                block.tick(frame)

    def on_click(self) -> None:
        self.toggle_class("-collapsed")
        self.tick(self.frame)


class SubagentsBar(Static):
    """The bar over the prompt: a click opens the window of subagents."""

    DEFAULT_CSS = f"""
    SubagentsBar {{ height: 1; color: {DIM}; text-wrap: nowrap; text-overflow: ellipsis; }}
    """

    class Opened(Message):
        """Asked to open the window."""

    def on_click(self) -> None:
        self.post_message(self.Opened())
