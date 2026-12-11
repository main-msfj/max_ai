"""A window over the chat, with tabs: a list at the left and, at the right,
the row under the cursor whole. ``/tools``, ``/mcp``, ``/skills`` and ``/agents``
are its tabs; ``/config`` and ``/activity`` are one each."""

from __future__ import annotations

import json
import typing as t
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from ...base.tools import CoreTool
from ...capabilities.a2a import A2AAgentConfig, A2ATool
from ...capabilities.mcp.tool import MCPTool
from .theme import CODE, DIM, ELEMENT, MUTED, PANEL, PRIMARY, TEXT, WARNING


@dataclass
class Entry:
    """One row of a tab."""

    line: Text  # the row in the list
    detail: Text  # all of it, shown at the right
    key: str = ""  # what enter gives; empty: enter does nothing
    disabled: bool = False  # a row the cursor skips


Tabs = dict[str, list[Entry]]  # the name of each tab and its rows
Pick = Callable[[str], Awaitable[Tabs | None]]  # enter on a row: the tabs again, or None to close


class PanelScreen(ModalScreen[str | None]):
    """The tabs in a window of its own: the chat below is not touched. ←→
    change the tab, ↑↓ move, esc closes. Enter on a row with a key calls
    ``on_pick`` and shows what it gives; without ``on_pick`` it closes with the key."""

    # Esc is the app's own key: it calls ``action_leave`` while this is open.
    BINDINGS = [
        Binding("left", "tab(-1)", show=False),
        Binding("right,tab", "tab(1)", show=False),
        Binding("shift+up", "detail(-1)", show=False),
        Binding("shift+down", "detail(1)", show=False),
    ]
    SCROLLBAR = f"""scrollbar-size: 1 1; scrollbar-background: {PANEL}; scrollbar-background-hover: {PANEL};
        scrollbar-background-active: {PANEL}; scrollbar-color: {ELEMENT};
        scrollbar-color-hover: {PRIMARY}; scrollbar-color-active: {PRIMARY};"""
    DEFAULT_CSS = f"""
    PanelScreen {{ align: center middle; background: {PANEL} 70%; }}
    PanelScreen > Vertical {{
        width: 100%; height: 100%; margin: 1 2; padding: 0 1; background: {PANEL};
        border: round {PRIMARY}; border-title-color: {TEXT}; border-title-style: bold;
        border-subtitle-color: {MUTED};
    }}
    PanelScreen #panel-tabs {{ height: 1; margin-bottom: 1; }}
    PanelScreen OptionList {{
        width: 3fr; height: 100%; border: none; padding: 0; background: {PANEL};
        text-wrap: nowrap; text-overflow: ellipsis; {SCROLLBAR}
    }}
    PanelScreen OptionList:focus {{ border: none; background: {PANEL}; background-tint: transparent; }}
    PanelScreen OptionList > .option-list--option-highlighted,
    PanelScreen OptionList:focus > .option-list--option-highlighted {{
        background: {ELEMENT}; color: {TEXT}; text-style: none;
    }}
    PanelScreen VerticalScroll {{
        width: 2fr; height: 100%; padding: 0 0 0 2; border-left: solid {ELEMENT}; {SCROLLBAR}
    }}
    """

    def __init__(
        self, heading: str, tabs: Tabs, first: str = "", hint: str = "", on_pick: Pick | None = None,
    ) -> None:
        super().__init__()
        self.heading = heading
        self.tabs = tabs
        self.at = first if first in tabs else next(iter(tabs))
        self.hint = hint
        self.on_pick = on_pick

    def compose(self) -> ComposeResult:
        with Vertical() as box:
            box.border_title = self.heading
            moves = ("←→ tab · " if len(self.tabs) > 1 else "") + "↑↓ move · shift+↑↓ read the right side"
            box.border_subtitle = " · ".join(part for part in (moves, self.hint, "esc close") if part)
            yield Static(id="panel-tabs")
            with Horizontal():
                yield OptionList()
                with VerticalScroll():
                    yield Static(id="panel-detail")

    def on_mount(self) -> None:
        self.show(self.at)
        self.query_one(OptionList).focus()

    def show(self, name: str, row: int | None = None) -> None:
        """The rows of the tab ``name``, the cursor on ``row`` (or the first that can be picked)."""
        # 1. The names of the tabs, the open one marked; one tab alone needs no names.
        self.at = name
        bar = Text()
        for tab in self.tabs:
            bar.append(f" {tab} ", style=f"bold {PANEL} on {PRIMARY}" if tab == name else MUTED)
            bar.append(" ")
        names = self.query_one("#panel-tabs", Static)
        names.update(bar)
        names.display = len(self.tabs) > 1
        # 2. Its rows.
        entries = self.tabs[name]
        rows = self.query_one(OptionList)
        rows.clear_options()
        # Each row says its tab: a key that arrives late is not taken for a row of another tab.
        rows.add_options([
            Option(entry.line, id=f"{name}:{index}", disabled=entry.disabled) for index, entry in enumerate(entries)
        ])
        self.query_one("#panel-detail", Static).update("")
        free = [index for index, entry in enumerate(entries) if not entry.disabled]
        if free:
            rows.highlighted = row if row in free else free[0]

    def entry(self, option: Option) -> Entry | None:
        """The row ``option`` stands for; None when it is of a tab already left."""
        tab, _, index = (option.id or "").rpartition(":")
        entries = self.tabs[self.at]
        return entries[int(index)] if tab == self.at and int(index) < len(entries) else None

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        entry = self.entry(event.option)
        if entry is not None:
            self.query_one("#panel-detail", Static).update(entry.detail)
            self.query_one(VerticalScroll).scroll_home(animate=False)

    async def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Enter on a row: what its key does, when it has one."""
        event.stop()
        # A second enter after the window closed, or on a row of the tab just left, does nothing.
        entry = self.entry(event.option)
        if not self.is_current or entry is None or not entry.key:
            return
        key = entry.key
        tabs = await self.on_pick(key) if self.on_pick is not None else None
        if not self.is_current:
            return
        if tabs is None:
            self.dismiss(key)
            return
        self.tabs = tabs
        self.show(self.at, event.option_index)

    def action_tab(self, step: int) -> None:
        names = list(self.tabs)
        self.show(names[(names.index(self.at) + step) % len(names)])

    def action_detail(self, step: int) -> None:
        """shift+↑↓: the right side moves a page, to read what does not fit."""
        side = self.query_one(VerticalScroll)
        side.scroll_to(y=side.scroll_y + step * max(side.size.height - 2, 1), animate=False)

    def action_leave(self) -> None:
        if self.is_current:
            self.dismiss(None)


class Catalog:
    """What the agent has, as the tabs of a window: its tools, its MCP
    servers, its skills and the other agents it can talk to."""

    TOOLS: t.ClassVar[str] = "Tools"
    MCP: t.ClassVar[str] = "MCP"
    SKILLS: t.ClassVar[str] = "Skills"
    AGENTS: t.ClassVar[str] = "Agents"

    @classmethod
    def tabs(
        cls, tools: Sequence[CoreTool], servers: Sequence[str], skills: Sequence[tuple[str, str]],
        agents: Sequence[A2AAgentConfig] = (),
    ) -> Tabs:
        return {
            cls.TOOLS: cls.tools(tools), cls.MCP: cls.mcp(servers, tools),
            cls.SKILLS: cls.skills(skills), cls.AGENTS: cls.agents(agents, tools),
        }

    @staticmethod
    def nothing(said: str) -> list[Entry]:
        return [Entry(Text(said, style=MUTED), Text(""), disabled=True)]

    @staticmethod
    def asks(tool: CoreTool) -> bool:
        """The tool asks before it runs, unless setting.json allows it."""
        return "ask" in str(getattr(tool.approval_mode, "value", tool.approval_mode)).lower()

    @classmethod
    def tool_line(cls, tool: CoreTool, name: str, indent: str = "") -> Text:
        """A tool in the list: its name, whether it asks, and the first line of what it does."""
        said = (tool.description or "").strip().splitlines()
        line = Text(f"{indent}{name:<{28 - len(indent)}.{28 - len(indent)}} ", style=f"bold {TEXT}")
        line.append(f"{'asks' if cls.asks(tool) else 'auto':<6}", style=WARNING if cls.asks(tool) else DIM)
        line.append(said[0] if said else "", style=MUTED)
        return line

    @classmethod
    def tool_detail(cls, tool: CoreTool) -> Text:
        """All of a tool: how it runs, what it does, and each parameter it takes."""
        # 1. Its name and how it runs.
        body = Text(f"{tool.name}\n", style=f"bold {PRIMARY}")
        said = ["asks approval" if cls.asks(tool) else "runs without asking"]
        said += [f"MCP server {tool.server_id}"] if isinstance(tool, MCPTool) else []
        said += [f"remote agent at {tool.config.url}"] if isinstance(tool, A2ATool) else []
        said += ["read only"] if tool.read_only else []
        said += ["found with search_tools"] if tool.deferred else []
        body.append(" · ".join(said) + "\n\n", style=MUTED)
        # 2. What it does, whole.
        body.append((tool.description or "").strip() + "\n", style=TEXT)
        # 3. Its parameters: name, type, whether it must be given, and what it is.
        found: dict[str, t.Any] = tool.parameters.get("properties") or {}
        required: list[str] = tool.parameters.get("required") or []
        if found:
            body.append("\nparameters\n", style=CODE)
        for name, given in found.items():
            # A server may send anything as a schema: what is not a mapping says nothing.
            schema: dict[str, t.Any] = given if isinstance(given, dict) else {}
            kind = schema.get("type") or ("one of several" if "anyOf" in schema else "any")
            body.append(f"  {name}", style=f"bold {TEXT}")
            body.append(f"  {kind}{'' if name in required else ' · optional'}\n", style=MUTED)
            if schema.get("description"):
                body.append(f"    {schema['description']}\n", style=TEXT)
            if schema.get("enum"):
                body.append(f"    one of: {json.dumps(schema['enum'], ensure_ascii=False)}\n", style=MUTED)
        return body

    @classmethod
    def tools(cls, tools: Sequence[CoreTool]) -> list[Entry]:
        """Every tool but the remote agents', which have their own tab."""
        return [
            Entry(cls.tool_line(tool, tool.name), cls.tool_detail(tool))
            for tool in tools if not isinstance(tool, A2ATool)
        ]

    @classmethod
    def agents(cls, agents: Sequence[A2AAgentConfig], tools: Sequence[CoreTool]) -> list[Entry]:
        """Each remote agent the agent was given: its tool, or that it cannot be reached now."""
        if not agents:
            return cls.nothing("This agent talks to no other agents.")
        reached = {tool.name: tool for tool in tools if isinstance(tool, A2ATool)}
        entries: list[Entry] = []
        for config in agents:
            tool = reached.get(config.tool_name)
            # 1. Reached: as its tool, with all it says of itself.
            if tool is not None:
                entries.append(Entry(cls.tool_line(tool, tool.name), cls.tool_detail(tool)))
                continue
            # 2. Not reached: named, with where it was looked for (the row can be read, it does nothing).
            line = Text(f"{config.tool_name:<28.28} ", style=f"bold {MUTED}")
            line.append("not available", style=WARNING)
            detail = Text(f"{config.tool_name}\n", style=f"bold {PRIMARY}")
            detail.append(f"not available · remote agent at {config.url}\n", style=WARNING)
            entries.append(Entry(line, detail))
        return entries

    @classmethod
    def mcp(cls, servers: Sequence[str], tools: Sequence[CoreTool]) -> list[Entry]:
        """Each server, then its tools under it."""
        if not servers:
            return cls.nothing("This agent has no MCP servers.")
        entries: list[Entry] = []
        for sid in servers:
            mine = [tool for tool in tools if isinstance(tool, MCPTool) and tool.server_id == sid]
            # 1. The server: how many tools it gave, or that it did not answer.
            line = Text("● ", style=PRIMARY if mine else WARNING)
            line.append(f"{sid}  ", style=f"bold {TEXT}")
            said = f"{len(mine)} tool{'s' if len(mine) != 1 else ''}" if mine else "not connected"
            line.append(said, style=MUTED if mine else WARNING)
            detail = Text(f"{sid}\n", style=f"bold {PRIMARY}")
            detail.append(f"{said}\n\n", style=MUTED if mine else WARNING)
            for tool in mine:
                detail.append(f"{tool.mcp_tool_name}\n", style=TEXT)
            entries.append(Entry(line, detail))
            # 2. Its tools, by the name the server gives them.
            entries += [Entry(cls.tool_line(tool, tool.mcp_tool_name, "  "), cls.tool_detail(tool)) for tool in mine]
        return entries

    @classmethod
    def skills(cls, skills: Sequence[tuple[str, str]]) -> list[Entry]:
        """Each skill; enter leaves ``/name`` written, ready for its task."""
        if not skills:
            return cls.nothing("This agent has no skills.")
        entries: list[Entry] = []
        for name, description in skills:
            line = Text(f"/{name:<27.27} ", style=f"bold {TEXT}")
            line.append(description.strip().split("\n")[0], style=MUTED)
            detail = Text(f"/{name}\n", style=f"bold {PRIMARY}")
            detail.append("enter writes it in the message, ready for what you ask of it\n\n", style=MUTED)
            detail.append(description.strip() + "\n", style=TEXT)
            entries.append(Entry(line, detail, key=f"/{name} "))
        return entries
