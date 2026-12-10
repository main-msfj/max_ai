"""Configuration objects for MCP server connections."""

from __future__ import annotations

import typing as t

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
)

from ...base.secret import Secret
from ...errors.mcp import MCPServerConfigError
from ...errors.secret import MissingSecretError
from ...types.tools import ToolApprovalMode

TransportProtocol = t.Literal["stdio", "sse", "streamable-http"]
HTTPTransportProtocol = t.Literal["sse", "streamable-http"]


class MCPServerConfig(BaseModel):
    """Base configuration for one MCP server.

    Secrets never live in a serialized config: ``secret`` stores the names
    of the env vars that hold them, read when the connection opens.
    """

    # An unknown name is an error, never ignored. There is no ``env`` or
    # ``headers``: what a server gets from us goes in ``secret``.
    model_config = ConfigDict(extra="forbid")

    server_id: str
    transport_protocol: TransportProtocol = "streamable-http"
    approval_mode: ToolApprovalMode = ToolApprovalMode.ASK_APPROVED
    resource_approval_mode: ToolApprovalMode | None = None
    tool_approval_modes: dict[str, ToolApprovalMode] = Field(default_factory=dict)
    # Connecting (handshake + tool discovery) may take at most this long.
    connect_timeout_seconds: float = Field(default=30.0, gt=0)
    # After a failed connection, runs skip this server for this long
    # instead of each paying connect_timeout_seconds again.
    retry_after_seconds: float = Field(default=60.0, ge=0)
    # Trusted: believe what the server says about its own tools (read-only,
    # destructive). Otherwise only this config decides what needs approval.
    trusted: bool = False
    # Required: a run fails if this server is unavailable. Otherwise the run
    # goes on and the server's tools answer that it is unavailable.
    required: bool = False

    @field_validator("server_id")
    @classmethod
    def _server_id_required(cls, value: str) -> str:
        if not value:
            raise MCPServerConfigError("server_id cannot be empty.")
        return value

    def secret_values(self, secret: Secret) -> dict[str, str]:
        """The secret's values, read now; one that is missing names this server."""
        try:
            return secret.values()
        except MissingSecretError as error:
            raise MCPServerConfigError(
                f"MCP server {self.server_id!r} needs the env var(s): {', '.join(error.names)}."
            ) from error

    @property
    def effective_resource_approval_mode(self) -> ToolApprovalMode:
        return self.resource_approval_mode or self.approval_mode


class StdioMCPServerConfig(MCPServerConfig):
    """Configuration for an MCP server launched over stdio."""

    transport_protocol: t.Literal["stdio"] = "stdio"
    command: str
    args: list[str] = Field(default_factory=list)
    secret: Secret | None = None  # None: the process gets no credentials

    @field_validator("secret")
    @classmethod
    def _for_a_process(cls, value: Secret | None) -> Secret | None:
        if value is not None and value.type != "env":
            raise MCPServerConfigError('A stdio server takes a secret of type="env".')
        return value

    @property
    def process_env(self) -> dict[str, str]:
        """What the child sees of our environment: the secret's values and
        nothing else (call when connecting)."""
        return self.secret_values(self.secret) if self.secret else {}

    @field_validator("command")
    @classmethod
    def _command_required(cls, value: str) -> str:
        if not value:
            raise MCPServerConfigError("command cannot be empty.")
        return value


class HTTPServerConfig(MCPServerConfig):
    """Configuration for an MCP server exposed over SSE or streamable HTTP."""

    transport_protocol: HTTPTransportProtocol = "streamable-http"
    url: str
    secret: Secret | None = None  # None: the server is used without authentication

    @field_validator("secret")
    @classmethod
    def _for_a_header(cls, value: Secret | None) -> Secret | None:
        if value is not None and value.type == "env":
            raise MCPServerConfigError('A server reached by URL takes a secret of type="bearer" or "api_key".')
        return value

    @field_validator("url")
    @classmethod
    def _url_required(cls, value: str) -> str:
        if not value:
            raise MCPServerConfigError("url cannot be empty.")
        return value

    @property
    def request_headers(self) -> dict[str, str]:
        """The header with the secret's value, the only one we add (call
        when connecting)."""
        if self.secret is None:
            return {}
        self.secret_values(self.secret)
        return self.secret.headers()


_server_list_adapter = TypeAdapter(list[StdioMCPServerConfig | HTTPServerConfig])


def serialize_mcp_servers(
    configs: t.Sequence[StdioMCPServerConfig | HTTPServerConfig],
) -> str:
    """Serialize a mixed server list as JSON, including its transport types."""
    return _server_list_adapter.dump_json(list(configs)).decode("utf-8")


def deserialize_mcp_servers(payload: str | bytes) -> list[MCPServerConfig]:
    """Restore concrete server configurations from JSON."""
    return _server_list_adapter.validate_json(payload)
