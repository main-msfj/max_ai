"""Configuration and state for remote agents reached over A2A."""

from __future__ import annotations

import re
import typing as t
from dataclasses import dataclass
from enum import Enum
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ...base.secret import Secret
from ...errors.a2a import A2AConfigError
from ...errors.secret import MissingSecretError
from ...types.tools import ToolApprovalMode


class A2AAgentConfig(BaseModel):
    """One remote agent the model may talk to.

    The secret never lives in a serialized config: ``secret`` stores the
    name of the env var that holds it, and its value goes only to ``url``'s
    own server, in a header.
    """

    # An unknown name is an error, never ignored. An error does not repeat
    # what was given: a wrong url may hold a password.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    ID_PATTERN: t.ClassVar[str] = r"[a-z][a-z0-9_]{0,57}"  # agent_<id> is the tool's name: 64 at most
    LOCAL: t.ClassVar[tuple[str, ...]] = ("localhost", "127.0.0.1", "::1")  # the only hosts reached without https
    PORTS: t.ClassVar[dict[str, int]] = {"http": 80, "https": 443}

    agent_id: str  # names the tool: agent_<agent_id>
    url: str  # the agent's address; its card is at <url>/.well-known/agent-card.json
    secret: Secret | None = None  # None: the agent is used without authentication
    approval_mode: ToolApprovalMode = ToolApprovalMode.ASK_APPROVED  # what is said leaves this machine
    timeout_seconds: float = Field(default=30.0, gt=0)  # one request to the agent may take this long
    wait_seconds: float = Field(default=10.0, ge=0)  # a call waits this long for a task, then leaves it running

    @field_validator("agent_id")
    @classmethod
    def _plain_id(cls, value: str) -> str:
        if not re.fullmatch(cls.ID_PATTERN, value):
            raise A2AConfigError(f"agent_id {value!r} must be snake_case, at most 58 characters.")
        return value

    @field_validator("secret")
    @classmethod
    def _for_a_header(cls, value: Secret | None) -> Secret | None:
        if value is not None and value.type == "env":
            raise A2AConfigError('A remote agent takes a secret of type="bearer" or "api_key".')
        return value

    @field_validator("url")
    @classmethod
    def _safe_url(cls, value: str) -> str:
        return cls.address(value)

    @classmethod
    def address(cls, value: str) -> str:
        """https, or plain http only to this same machine; never with a user or password in it."""
        parts = urlsplit(value)
        # Said without the address: it holds a password.
        if parts.username or parts.password:
            raise A2AConfigError("url must not carry a user or a password: what the agent asks of us goes in secret.")
        if not parts.hostname or parts.scheme not in cls.PORTS:
            raise A2AConfigError(f"url {value!r} is not an http(s) address.")
        if parts.scheme == "http" and parts.hostname not in cls.LOCAL:
            raise A2AConfigError(f"url {value!r} must be https: only localhost is reached without it.")
        return value.rstrip("/")

    @property
    def tool_name(self) -> str:
        return f"agent_{self.agent_id}"

    @property
    def headers(self) -> dict[str, str]:
        """The header with the secret's value, the only one we add (call when sending)."""
        if self.secret is None:
            return {}
        try:
            return self.secret.headers()
        except MissingSecretError as error:
            raise A2AConfigError(
                f"Agent {self.agent_id!r} needs the env var(s): {', '.join(error.names)}."
            ) from error

    @classmethod
    def origin(cls, url: str) -> tuple[str, str, int]:
        """The server a URL names: its scheme, host and port."""
        parts = urlsplit(url)
        return parts.scheme, parts.hostname or "", parts.port or cls.PORTS.get(parts.scheme, 0)

    def at_home(self, url: str) -> str:
        """``url`` moved to this agent's own server: its path, our scheme, host and port."""
        mine, theirs = urlsplit(self.url), urlsplit(url)
        return urlunsplit((mine.scheme, mine.netloc, theirs.path, theirs.query, ""))

    def serves(self, url: str) -> bool:
        """``url`` is on this agent's own server: the secret may go there."""
        return self.origin(url) == self.origin(self.url)


class A2AState(str, Enum):
    """How what a remote agent was asked stands."""

    DONE = "done"  # it answered
    WORKING = "working"  # it still runs: the answer comes later
    INPUT_REQUIRED = "input_required"  # it asks something before it goes on
    FAILED = "failed"  # failed, refused, or it wants credentials we do not give
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class A2AAnswer:
    """What a remote agent said to one message, or how one of its tasks stands."""

    state: A2AState
    text: str  # the answer, the question, or why it did not finish
    context_id: str | None = None  # the conversation, to go on with it
    task_id: str | None = None  # None: it answered with a message, there is no task


class A2ATask(BaseModel):
    """A task a remote agent still runs; kept in ``RunContext.a2a_tasks``."""

    task_id: str
    agent_id: str
    tool_name: str
    name: str = ""  # the first line of what it was asked
    stopped: bool = False  # the user stopped it from the host

    @property
    def key(self) -> str:
        """Where it is kept in ``RunContext.a2a_tasks``: two agents may give the same task id."""
        return f"{self.agent_id}/{self.task_id}"
