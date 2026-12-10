"""Every exception of max_ai, in one place."""

from .a2a import A2AAgentError, A2AConfigError, A2AError
from .client import ClientError
from .context import ChatHistoryError
from .embeddings import EmbeddingError
from .harness import HarnessError
from .mcp import (
    MCPConnectionLost,
    MCPError,
    MCPServerConfigError,
    MCPServerNotFoundError,
    MCPServerRegistrationError,
    MCPServerUnavailableError,
    MCPTaskRunning,
    MCPToolContentError,
    MCPToolError,
    MCPToolExecutionError,
)
from .middleware import StopRun
from .sandbox import SandboxError
from .secret import MissingSecretError, SecretError
from .skills import SkillError
from .stacks import StackError
from .tools import ToolDefinitionError, ToolRegistryError, ToolRetry

__all__ = [
    "A2AAgentError",
    "A2AConfigError",
    "A2AError",
    "ChatHistoryError",
    "ClientError",
    "EmbeddingError",
    "HarnessError",
    "MCPConnectionLost",
    "MCPError",
    "MCPServerConfigError",
    "MissingSecretError",
    "SecretError",
    "MCPServerNotFoundError",
    "MCPServerRegistrationError",
    "MCPServerUnavailableError",
    "MCPTaskRunning",
    "MCPToolContentError",
    "MCPToolError",
    "MCPToolExecutionError",
    "SandboxError",
    "SkillError",
    "StackError",
    "StopRun",
    "ToolDefinitionError",
    "ToolRegistryError",
    "ToolRetry",
]
