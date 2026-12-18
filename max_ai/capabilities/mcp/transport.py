"""Create MCP SDK v2 clients from serializable server configurations."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable, Mapping, Sequence

import httpx2
from mcp import Client, StdioServerParameters
from mcp.client.extension import ClientExtension
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client

from ._model import HTTPServerConfig, MCPServerConfig, StdioMCPServerConfig


def create_mcp_client(
    config: MCPServerConfig,
    secrets: Mapping[str, str],
    extensions: Sequence[ClientExtension] | None = None,
    on_status: Callable[[int], None] | None = None,
) -> Client:
    """The v2 client probes 2026-07-28 and falls back to legacy MCP. ``on_status``
    is told the status of each HTTP answer: the SDK's own errors do not carry it."""
    if isinstance(config, StdioMCPServerConfig):
        return Client(StdioServerParameters(
            command=config.command, args=config.args, env=config.process_env(secrets) or None,
        ), extensions=extensions)
    if isinstance(config, HTTPServerConfig):
        headers = config.request_headers(secrets)

        async def answered(response: httpx2.Response) -> None:
            if on_status is not None:
                on_status(response.status_code)

        def http(
            headers: dict[str, str] | None = None, timeout: httpx2.Timeout | None = None,
            auth: httpx2.Auth | None = None,
        ) -> httpx2.AsyncClient:
            return httpx2.AsyncClient(
                headers=headers, timeout=timeout, auth=auth, event_hooks={"response": [answered]}
            )

        if config.transport_protocol == "sse":
            return Client(
                sse_client(config.url, headers=headers, httpx_client_factory=http),
                extensions=extensions,
            )

        @asynccontextmanager
        async def transport() -> AsyncIterator[object]:
            async with httpx2.AsyncClient(
                headers=headers, event_hooks={"response": [answered]}
            ) as http_client:
                async with streamable_http_client(
                    config.url, http_client=http_client
                ) as streams:
                    yield streams

        return Client(transport(), extensions=extensions)
    raise TypeError(f"Unsupported MCP server config: {type(config).__name__}")
