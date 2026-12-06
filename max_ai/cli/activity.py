"""``/activity``: what each turn did and how long each part took, read from
the spans the tracing middleware keeps in the session file."""

from __future__ import annotations

import json
import sqlite3
import typing as t
from datetime import datetime

from rich.text import Text

from ..agents.agent import Agent
from ..base.session_store import CoreSessionStore
from ..capabilities.middleware import TracingMiddleware
from ..capabilities.session_store.sqlite import SQLiteSessionStore
from .panel import Entry
from .theme import CODE, ERROR, MUTED, PRIMARY, TEXT, WARNING

if t.TYPE_CHECKING:
    from opentelemetry.sdk.trace import SpanProcessor

    from ..capabilities.middleware.span_store import SavedSpan, SQLiteSpanExporter


class Activity:
    """The spans of this CLI's turns: kept as they end, read back to be shown."""

    BAR = 20  # the width of a turn in the list of its spans
    LEVEL: t.ClassVar[str] = "langfuse.observation.level"

    def __init__(self, kept: SQLiteSpanExporter, writer: SpanProcessor) -> None:
        self.kept = kept
        self.writer = writer

    @classmethod
    def open(cls, agent: Agent, store: CoreSessionStore | None) -> Activity | None:
        """Keep the spans of ``agent`` in the file of ``store``. None when
        there is no such file, it cannot be opened, or the OpenTelemetry SDK is not installed."""
        tracing = next((item for item in agent.middlewares if isinstance(item, TracingMiddleware)), None)
        if tracing is None or not isinstance(store, SQLiteSessionStore):
            return None
        try:
            from ..capabilities.middleware.span_store import SQLiteSpanExporter
        except ImportError:
            return None
        # A file that cannot be opened leaves the CLI without /activity, not closed.
        try:
            kept = SQLiteSpanExporter(store.path)
        except (sqlite3.Error, OSError):
            return None
        return cls(kept, tracing.export_to(kept))

    def close(self) -> None:
        self.writer.shutdown()

    def turns(self, user_id: str, session_id: str) -> list[SavedSpan]:
        """The turns of one conversation, the newest first; what still waits to be written goes first."""
        self.writer.force_flush()
        return self.kept.turns(user_id, session_id)

    def spans(self, trace_id: str) -> list[SavedSpan]:
        return self.kept.spans(trace_id)

    # -------- HOW THEY ARE SHOWN ------------------------------------------------------
    @staticmethod
    def took(nanoseconds: int) -> str:
        seconds = nanoseconds / 1_000_000_000
        return f"{seconds * 1000:.0f}ms" if seconds < 1 else f"{seconds:.1f}s"

    @classmethod
    def turn_line(cls, turn: SavedSpan) -> Text:
        """A turn in the window: when, how long, what it used, how it ended and what was asked."""
        found = turn.attributes
        when = datetime.fromtimestamp(turn.started_ns / 1_000_000_000).strftime("%H:%M:%S")
        cancelled = bool(found.get("max_ai.cancelled"))
        ended = "cancelled" if cancelled else str(found.get("max_ai.finish_reason") or turn.status.lower())
        color = ERROR if turn.status == "ERROR" else WARNING if cancelled else PRIMARY
        asked = str(found.get("langfuse.trace.input") or "after your answer").strip().splitlines()
        line = Text("● ", style=color, no_wrap=True, overflow="ellipsis")
        line.append(f"{when}  ", style=f"bold {TEXT}")
        line.append(asked[0][:70] if asked else "", style=f"bold {TEXT}")
        tokens = f"{found.get('gen_ai.usage.input_tokens', 0):,} in · {found.get('gen_ai.usage.output_tokens', 0):,} out"
        line.append(f"   {cls.took(turn.ended_ns - turn.started_ns)} · {tokens} · {ended}", style=MUTED)
        return line

    @classmethod
    def span_line(cls, span: SavedSpan, turn: SavedSpan) -> Text:
        """A span under its turn: its step, its name, where in the turn it
        ran, how long, and what matters of it."""
        # 1. Where it ran: a bar from its start to its end, or a dot for a moment.
        whole = max(turn.ended_ns - turn.started_ns, 1)
        start = min(int((span.started_ns - turn.started_ns) / whole * cls.BAR), cls.BAR - 1)
        length = span.ended_ns - span.started_ns
        mark = "·" if not length else "█" * max(1, round(length / whole * cls.BAR))
        bar = (" " * max(start, 0) + mark)[: cls.BAR].ljust(cls.BAR)
        # 2. Its step and its name, without the words every span of its kind repeats.
        step = span.attributes.get("max_ai.step")
        model, tool = span.name.startswith("chat "), span.name.startswith("execute_tool ")
        name = span.name.removeprefix("execute_tool ").removeprefix("chat ")
        kind = "model " if model else "tool " if tool else ""
        failed = span.status == "ERROR"
        warned = span.attributes.get(cls.LEVEL) == "WARNING" or bool(span.attributes.get("max_ai.cancelled"))
        color = ERROR if failed else WARNING if warned else PRIMARY if model else CODE if tool else MUTED
        line = Text(f"   {step if step is not None else ' ':>2}  ", style=MUTED, no_wrap=True, overflow="ellipsis")
        line.append(f"{(kind + name):<21.21} ", style=color)
        line.append(bar, style=color)
        line.append(f" {cls.took(length) if length else '':>7}  ", style=TEXT)
        line.append(cls.notes(span), style=MUTED)
        return line

    @classmethod
    def notes(cls, span: SavedSpan) -> str:
        """What matters of a span, in a few words."""
        found, said = span.attributes, []
        if span.status == "ERROR":
            said.append("error")
        if found.get("max_ai.cancelled"):
            said.append("cancelled")
        if "gen_ai.usage.input_tokens" in found:
            said.append(f"↑{found['gen_ai.usage.input_tokens']:,} ↓{found.get('gen_ai.usage.output_tokens', 0):,}")
        if cached := found.get("gen_ai.usage.cache_read.input_tokens"):
            said.append(f"{cached:,} cached")
        if (first := found.get("max_ai.time_to_first_token_ms")) is not None:
            said.append(f"1st {first}ms")
        if found.get("max_ai.tool.status") == "rejected":
            said.append("rejected")
        if (waited := found.get("max_ai.approval.waited_ms")) is not None:
            said.append(f"decided in {cls.took(waited * 1_000_000)}")
        if "max_ai.compaction.tokens_before" in found:
            said.append(f"{found['max_ai.compaction.tokens_before']:,} → {found.get('max_ai.compaction.tokens_after', 0):,} tokens")
        for key in ("max_ai.retry.reason", "max_ai.notice.kind", "max_ai.approval.reason"):
            if found.get(key):
                said.append(str(found[key]))
        return " · ".join(said)

    @classmethod
    def detail(cls, span: SavedSpan) -> Text:
        """Everything kept of one span: when, how long, how it ended, and each thing it says."""
        body = Text()
        color = ERROR if span.status == "ERROR" else WARNING if span.attributes.get(cls.LEVEL) == "WARNING" else PRIMARY
        body.append(f"{span.name}\n", style=f"bold {color}")
        when = datetime.fromtimestamp(span.started_ns / 1_000_000_000).strftime("%H:%M:%S.%f")[:-3]
        ended = "error" if span.status == "ERROR" else "cancelled" if span.attributes.get("max_ai.cancelled") else "ok"
        body.append(f"{when} · {cls.took(span.ended_ns - span.started_ns)} · {ended}\n\n", style=MUTED)
        # Short things first, one a line; what is long (the content) below, with its lines.
        said = {key: cls.readable(value) for key, value in sorted(span.attributes.items())}
        width = max((len(key) for key in said), default=0)
        for key, value in said.items():
            if "\n" not in value and len(value) <= 80:
                body.append(f"{key:<{width}}  ", style=CODE)
                body.append(f"{value}\n", style=TEXT)
        for key, value in said.items():
            if "\n" in value or len(value) > 80:
                body.append(f"\n{key}\n", style=CODE)
                body.append(f"  {value}\n", style=TEXT)
        return body

    @classmethod
    def entries(cls, turns: list[tuple[SavedSpan, list[SavedSpan]]]) -> list[Entry]:
        """The rows of the window: one a turn, then one a span of it; a blank row between turns."""
        rows: list[Entry] = []
        for turn, spans in turns:
            if rows:
                rows.append(Entry(Text(""), Text(""), disabled=True))
            rows.append(Entry(cls.turn_line(turn), cls.detail(turn)))
            rows += [Entry(cls.span_line(span, turn), cls.detail(span)) for span in spans if span.parent_id is not None]
        return rows

    @staticmethod
    def readable(value: t.Any) -> str:
        """A value as it reads best: JSON kept as text is shown with its lines."""
        if isinstance(value, str) and value[:1] in "{[":
            try:
                return json.dumps(json.loads(value), indent=2, ensure_ascii=False).replace("\n", "\n  ")
            except ValueError:
                pass
        return str(value).replace("\n", "\n  ")
