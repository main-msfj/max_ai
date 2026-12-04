"""What a host is told about a background task."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..base.sandbox import TaskStatus


class BackgroundType(str, Enum):
    """Where a background task runs."""

    BASH = "bash"  # in the sandbox
    MCP = "mcp"  # on an MCP server


@dataclass(frozen=True)
class BackgroundTask:
    """What a host is told about one background task, once."""

    type: BackgroundType
    id: str
    state: TaskStatus  # RUNNING: the watch is over and it still runs
    name: str  # the command, or the MCP tool
