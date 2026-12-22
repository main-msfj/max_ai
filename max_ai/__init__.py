"""max_ai: framework for production LLM agents.

The common entry points are re-exported here::

    from max_ai import Agent, OpenAIChatCompletionClient, tool

All re-exports are lazy (resolved on first attribute access), so
``import max_ai`` stays cheap and subpackages keep their import order.
"""

import importlib
import os
import typing as t
from importlib.metadata import PackageNotFoundError, version

# The A2A SDK reads this when it is imported: without it, each step inside the SDK is a
# span and they bury ours. Set it to "true" to see them.
os.environ.setdefault("OTEL_INSTRUMENTATION_A2A_SDK_ENABLED", "false")

try:
    __version__ = version("maxai")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "0.0.0"

__all__ = [
    "__version__",
    "Agent",
    "FunctionAsTool",
    "OpenAIChatCompletionClient",
    "OpenRouterChatCompletionClient",
    "RunContext",
    "ToolApprovalMode",
    "tool",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Agent": ("max_ai.agents", "Agent"),
    "FunctionAsTool": ("max_ai.capabilities.tools.function_as_tool", "FunctionAsTool"),
    "OpenAIChatCompletionClient": (
        "max_ai.capabilities.clients.openai", "OpenAIChatCompletionClient",
    ),
    "OpenRouterChatCompletionClient": (
        "max_ai.capabilities.clients.openrouter", "OpenRouterChatCompletionClient",
    ),
    "RunContext": ("max_ai.types.run_context", "RunContext"),
    "ToolApprovalMode": ("max_ai.types.tools", "ToolApprovalMode"),
    "tool": ("max_ai.capabilities.tools.decorator", "tool"),
}

if t.TYPE_CHECKING:  # static analyzers see the real symbols
    from .agents import Agent
    from .capabilities.clients.openai import OpenAIChatCompletionClient
    from .capabilities.clients.openrouter import OpenRouterChatCompletionClient
    from .capabilities.tools.decorator import tool
    from .capabilities.tools.function_as_tool import FunctionAsTool
    from .types.run_context import RunContext
    from .types.tools import ToolApprovalMode


def __getattr__(name: str) -> t.Any:
    """Resolve a lazily exported attribute."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = target
    return getattr(importlib.import_module(module_name), attr)
