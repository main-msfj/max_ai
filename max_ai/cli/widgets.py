"""Input widgets for the terminal chat."""

from __future__ import annotations

import shlex
import typing as t

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widgets import OptionList, Static, TextArea, Tree
from textual.widgets.option_list import Option

from .theme import DIM, ELEMENT, MUTED, PANEL, PRIMARY, TEXT


class WorkspaceTree(Tree[str]):
    """The files of the session's workspace, as its sandbox lists them: the
    same panel whether the files are on this computer, in a container or
    in the cloud."""

    ICON_NODE = "▸ "
    ICON_NODE_EXPANDED = "▾ "
    DEPTH: t.ClassVar[int] = 4  # folders deep
    MOST: t.ClassVar[int] = 400  # entries at most
    # What is never worth showing: the tools' own folders and caches.
    HIDDEN: t.ClassVar[frozenset[str]] = frozenset({
        ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache",
        ".mypy_cache", ".DS_Store", ".idea", ".vscode", ".devcontainer", ".claude",
    })
    # Runs where the files are: prints ``d path`` or ``f path`` for each entry.
    SCRIPT: t.ClassVar[str] = (
        "import os, sys\n"
        "root, depth, hidden = sys.argv[1], int(sys.argv[2]), set(sys.argv[3].split(','))\n"
        "for folder, names, files in os.walk(root):\n"
        "    inside = os.path.relpath(folder, root)\n"
        "    inside = '' if inside == '.' else inside\n"
        "    names[:] = sorted(name for name in names if name not in hidden)\n"
        "    for name in names:\n"
        "        print('d', os.path.join(inside, name))\n"
        "    for name in sorted(files):\n"
        "        if name not in hidden:\n"
        "            print('f', os.path.join(inside, name))\n"
        "    if inside.count(os.sep) + 2 >= depth:\n"
        "        names[:] = []\n"
    )

    @classmethod
    def command(cls, workspace: str) -> str:
        """The command that lists ``workspace``, for any machine with python3."""
        hidden = ",".join(sorted(cls.HIDDEN))
        script, folder = shlex.quote(cls.SCRIPT), shlex.quote(workspace)
        return f"python3 -c {script} {folder} {cls.DEPTH} {hidden} | head -n {cls.MOST}"

    @staticmethod
    def read(printed: str) -> list[tuple[str, bool]]:
        """What the listing printed, as (path, is a folder)."""
        entries: list[tuple[str, bool]] = []
        for line in printed.splitlines():
            kind, _, path = line.partition(" ")
            if kind in ("d", "f") and path:
                entries.append((path, kind == "d"))
        return entries

    def show(self, entries: list[tuple[str, bool]]) -> None:
        """Draw ``entries``; a folder that was open stays open."""
        # 1. What the user had open.
        opened: set[str] = set()
        pending = list(self.root.children)
        while pending:
            node = pending.pop()
            if node.is_expanded and node.data is not None:
                opened.add(node.data)
            pending += list(node.children)

        # 2. Sorted, a folder always comes before what it holds.
        self.clear()
        folders = {"": self.root}
        for path, is_folder in sorted(entries):
            parent, _, name = path.rpartition("/")
            where = folders.get(parent)
            if where is None:
                continue
            if is_folder:
                folders[path] = where.add(name, data=path, expand=path in opened)
            else:
                where.add_leaf(name, data=path)


class PromptEditor(TextArea):
    """Enter submits; Shift+Enter or Ctrl+J inserts a line break.

    While the slash menu is open, up/down move its highlight and tab
    completes; otherwise those keys fall through to normal editing.
    """

    BINDINGS = [
        Binding("enter,ctrl+enter", "submit", "Send", priority=True),
        Binding("shift+enter,ctrl+j", "newline", "New line", priority=True),
        Binding("up", "menu_move(-1)", show=False, priority=True),
        Binding("down", "menu_move(1)", show=False, priority=True),
        Binding("tab", "menu_complete", show=False, priority=True),
        Binding("left", "tab_move(-1)", show=False, priority=True),
        Binding("right", "tab_move(1)", show=False, priority=True),
    ]

    menu_open = False
    # Set while a question form is open: ←→ switch questions (empty prompt only).
    tabs_open = False

    class Submitted(Message):
        pass

    class MenuMove(Message):
        def __init__(self, delta: int) -> None:
            super().__init__()
            self.delta = delta

    class MenuComplete(Message):
        pass

    class TabMove(Message):
        def __init__(self, delta: int) -> None:
            super().__init__()
            self.delta = delta

    def action_submit(self) -> None:
        self.post_message(self.Submitted())

    def action_newline(self) -> None:
        self.insert("\n")

    # These bindings replace TextArea's own up/down/tab, so with the menu
    # closed they must do the normal editing themselves.
    def action_menu_move(self, delta: int) -> None:
        if self.menu_open:
            self.post_message(self.MenuMove(delta))
        elif delta < 0:
            self.action_cursor_up()
        else:
            self.action_cursor_down()

    def action_tab_move(self, delta: int) -> None:
        if self.tabs_open and not self.text:
            self.post_message(self.TabMove(delta))
        elif delta < 0:
            self.action_cursor_left()
        else:
            self.action_cursor_right()

    def action_menu_complete(self) -> None:
        if self.menu_open:
            self.post_message(self.MenuComplete())
        else:
            self.screen.focus_next()


class CommandMenu(OptionList):
    """Slash-command picker under the composer. Never focused: the prompt
    keeps the cursor and drives the highlight."""

    can_focus = False

    DEFAULT_CSS = f"""
    CommandMenu {{
        height: auto; max-height: 10; display: none; border: none;
        background: {PANEL}; padding: 0 1; scrollbar-size: 1 1;
    }}
    CommandMenu > .option-list--option-highlighted {{ background: {ELEMENT}; }}
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.entries: list[tuple[str, str, str]] = []

    def show(self, entries: list[tuple[str, str, str]], accent: str) -> None:
        """``entries`` are ``(command, description, kind)`` tuples."""
        self.entries = entries
        self.clear_options()
        width = max(len(cmd) for cmd, _, _ in entries) + 3
        for cmd, desc, kind in entries:
            label = Text()
            label.append(f"{cmd:<{width}}", style=f"bold {accent}")
            if kind != "command":
                label.append(f"[{kind}] ", style=DIM)
            first = desc.strip().splitlines()[0] if desc.strip() else ""
            label.append(first if len(first) <= 64 else first[:63] + "…", style=MUTED)
            self.add_option(Option(label))
        self.highlighted = 0
        self.display = True

    def hide(self) -> None:
        self.display = False
        self.entries = []

    def move(self, delta: int) -> None:
        if not self.entries:
            return
        current = self.highlighted or 0
        self.highlighted = (current + delta) % len(self.entries)

    @property
    def selected(self) -> tuple[str, str, str] | None:
        if not self.entries or self.highlighted is None:
            return None
        return self.entries[self.highlighted]


class InfoPanel(VerticalScroll):
    """A /command's output in a small panel above the composer; the chat
    stays in view. esc or a click on it closes it."""

    can_focus = False

    DEFAULT_CSS = f"""
    InfoPanel {{
        display: none; height: auto; max-height: 45vh; margin: 1 0 0 0; padding: 0 1;
        background: {PANEL}; border: round {PRIMARY}; scrollbar-size: 1 1;
        border-title-color: {TEXT}; border-title-style: bold; border-subtitle-color: {DIM};
        scrollbar-background: {PANEL}; scrollbar-background-hover: {PANEL};
        scrollbar-background-active: {PANEL}; scrollbar-color: {ELEMENT};
        scrollbar-color-hover: {PRIMARY}; scrollbar-color-active: {PRIMARY};
    }}
    """

    def compose(self) -> ComposeResult:
        yield Static(id="info-body")

    def show(self, title: str, body: Text) -> None:
        self.border_title = title
        self.border_subtitle = "esc or click to close"
        self.query_one("#info-body", Static).update(body)
        self.display = True
        self.scroll_home(animate=False)

    def hide(self) -> None:
        self.display = False

    @property
    def body(self) -> str:
        return str(self.query_one("#info-body", Static).render())

    def on_click(self) -> None:
        self.hide()
