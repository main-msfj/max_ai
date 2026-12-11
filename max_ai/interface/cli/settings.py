"""``/settings``: the user's own rules as JSON, edited whole."""

from __future__ import annotations

import json
import re
import typing as t

from rich.style import Style
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Static, TextArea
from textual.widgets.text_area import TextAreaTheme

from ...core.harness.permission import PermissionPolicy, Permissions
from .theme import CODE, DIM, ELEMENT, ERROR, MUTED, PANEL, PRIMARY, TEXT

Rules = dict[str, list[str]]


class RulesEditor(TextArea):
    """The JSON of the rules, colored: the lists, the tool of each rule, and the signs dim."""

    COLORS: t.ClassVar[tuple[tuple[str, str], ...]] = (
        (r'^\s*[{}\[\]],?\s*$|(?<="):\s*\[?\]?,?\s*$|(?<="),\s*$', DIM),  # the signs of JSON, not a rule's
        (r'"(?=\s*$|,\s*$)|^\s*"', DIM),  # the quotes around a rule
        (r'^\s*"(\w+)"(?=\s*:)', f"bold {PRIMARY}"),  # allow, ask, deny
        (r'^\s*"([\w.*-]+)(?=\(|",?\s*$)', CODE),  # the tool a rule names
    )

    def get_line(self, line_index: int) -> Text:
        line = super().get_line(line_index)
        for pattern, color in self.COLORS:
            for found in re.finditer(pattern, line.plain):
                group = 1 if found.groups() else 0
                line.stylize(color, found.start(group), found.end(group))
        return line


class SettingsScreen(ModalScreen[Rules | None]):
    """The rules in an editor: ctrl+s keeps them when they are good JSON and
    every rule is one the harness accepts; esc leaves them as they were."""

    HINT = "ctrl+s save · esc leave without saving"
    HELP = "One rule per line: a tool, or tool(pattern). It counts at once."
    # Esc is the app's own key: it calls ``action_leave`` while this is open.
    BINDINGS = [Binding("ctrl+s", "save", "Save", priority=True)]
    # The editor in the CLI's own colors, not the widget's.
    THEME = TextAreaTheme(
        name="max_ai",
        base_style=Style(color=TEXT, bgcolor=PANEL),
        gutter_style=Style(color=DIM, bgcolor=PANEL),
        cursor_line_style=Style(bgcolor=ELEMENT),
        cursor_line_gutter_style=Style(color=TEXT, bgcolor=ELEMENT),
        cursor_style=Style(color=PANEL, bgcolor=TEXT),
        selection_style=Style(bgcolor="#3a3a44"),
    )
    DEFAULT_CSS = f"""
    SettingsScreen {{ align: center middle; background: {PANEL} 70%; }}
    SettingsScreen > Vertical {{
        width: 100%; height: 100%; margin: 1 2; padding: 0 1; background: {PANEL};
        border: round {PRIMARY}; border-title-color: {TEXT}; border-title-style: bold;
        border-subtitle-color: {MUTED};
    }}
    SettingsScreen #settings-help {{ height: 1; color: {MUTED}; margin-bottom: 1; }}
    SettingsScreen TextArea, SettingsScreen TextArea:focus {{
        height: 1fr; border: none; padding: 0; background: {PANEL}; scrollbar-size: 1 1;
        scrollbar-background: {PANEL}; scrollbar-background-hover: {PANEL};
        scrollbar-background-active: {PANEL}; scrollbar-corner-color: {PANEL};
        scrollbar-color: {ELEMENT}; scrollbar-color-hover: {PRIMARY}; scrollbar-color-active: {PRIMARY};
    }}
    SettingsScreen #settings-error {{ height: auto; color: {ERROR}; }}
    """

    def __init__(self, rules: Rules, policy: PermissionPolicy | None = None) -> None:
        super().__init__()
        self.policy = policy  # the agent's: a rule is checked with it; None: the harness's own
        # Every list is shown, also the empty ones: where a rule goes is seen.
        self.rules = {kind: list(rules.get(kind, [])) for kind in Permissions.KINDS}

    def compose(self) -> ComposeResult:
        with Vertical() as box:
            box.border_title = "your permissions"
            box.border_subtitle = self.HINT
            yield Static(f"{self.counts(self.rules)} · {self.HELP}", id="settings-help")
            # A long rule stays on its line and scrolls sideways: one line, one rule.
            yield RulesEditor(
                json.dumps(self.rules, indent=2), show_line_numbers=True, soft_wrap=False,
                tab_behavior="indent", id="settings-text",
            )
            yield Static(id="settings-error")

    def on_mount(self) -> None:
        editor = self.query_one(TextArea)
        editor.register_theme(self.THEME)
        editor.theme = self.THEME.name
        editor.focus()

    @staticmethod
    def counts(rules: Rules) -> str:
        return " · ".join(f"{kind} {len(rules[kind])}" for kind in Permissions.KINDS)

    def action_leave(self) -> None:
        self.dismiss(None)

    def action_save(self) -> None:
        """Keep what is written, or say what is wrong with it and stay."""
        found = self.read(self.query_one(TextArea).text, self.policy)
        if isinstance(found, str):
            self.query_one("#settings-error", Static).update(found)
            return
        self.dismiss(found)

    @staticmethod
    def read(text: str, policy: PermissionPolicy | None = None) -> Rules | str:
        """The rules written in ``text``, or why they cannot be kept."""
        # 1. JSON, with the three lists and nothing else.
        try:
            written: t.Any = json.loads(text)
        except ValueError as error:
            return f"Not JSON: {error}"
        if not isinstance(written, dict) or set(t.cast("dict[str, t.Any]", written)) - set(Permissions.KINDS):
            return "Only these lists: " + ", ".join(Permissions.KINDS) + "."
        given = t.cast("dict[str, t.Any]", written)
        # 2. Each rule is text the harness accepts.
        rules: Rules = {}
        checker = Permissions(policy)
        for kind in Permissions.KINDS:
            items: t.Any = given.get(kind, [])
            if not isinstance(items, list):
                return f"{kind} is a list of rules."
            rules[kind] = []
            for rule in t.cast("list[t.Any]", items):
                if not isinstance(rule, str):
                    return f"{kind}: a rule is text, like \"bash(git status:*)\"."
                if why := checker.refuses(kind, rule.strip()):
                    return f"{kind}: {rule} — {why}."
                if rule.strip() not in rules[kind]:
                    rules[kind].append(rule.strip())
        return rules
