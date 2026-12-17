"""Secrets: a config stores the names of the keys it needs, and nothing else.
The values come with each run, ``agent.run(..., secrets={"NAME": value})``."""

from __future__ import annotations

import typing as t

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..errors.secret import MissingSecretError, SecretError


class Secret(BaseModel):
    """The names of some keys. There is nowhere here to write a value."""

    # An error never repeats what was given: it may be a value put by mistake.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    keys: list[str] = Field(min_length=1)

    def found(self, given: t.Mapping[str, str]) -> dict[str, str]:
        """The keys of this secret that are in ``given``, the secrets of the run."""
        return {name: given[name] for name in self.keys if given.get(name)}

    def missing(self, given: t.Mapping[str, str]) -> list[str]:
        """The names of the keys that were not given."""
        return [name for name in self.keys if not given.get(name)]

    def values(self, given: t.Mapping[str, str]) -> dict[str, str]:
        """Every key with its value, or an error that names what is missing."""
        if missing := self.missing(given):
            raise MissingSecretError(missing)
        return self.found(given)


class SkillSecret(Secret):
    """The keys the commands of the skills see, as environment variables of the sandbox."""


class MCPSecret(Secret):
    """What an MCP server needs to know who we are."""

    type: t.Literal["bearer", "api_key", "env"]  # bearer: Authorization; api_key: ``header``; env: a process
    header: str | None = None  # where an api_key goes, e.g. "x-api-key"

    @model_validator(mode="after")
    def _one_way(self) -> t.Self:
        if self.type != "env" and len(self.keys) != 1:
            raise SecretError("A bearer or api_key secret has exactly one key.")
        if (self.type == "api_key") != bool(self.header):
            raise SecretError('type="api_key" needs a header; the others take none.')
        return self

    def headers(self, given: t.Mapping[str, str]) -> dict[str, str]:
        """The header that carries the key."""
        if self.type == "env":
            raise SecretError("An env secret goes to a process, never in a header.")
        (value,) = self.values(given).values()
        if self.type == "bearer":
            return {"Authorization": f"Bearer {value}"}
        return {t.cast("str", self.header): value}


class A2ASecret(MCPSecret):
    """What a remote agent needs to know who we are: always in a header."""

    @model_validator(mode="after")
    def _in_a_header(self) -> t.Self:
        if self.type == "env":
            raise SecretError('A remote agent takes a secret of type="bearer" or "api_key".')
        return self


__all__ = ["A2ASecret", "MCPSecret", "MissingSecretError", "Secret", "SecretError", "SkillSecret"]
