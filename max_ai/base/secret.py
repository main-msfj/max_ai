"""A secret: the names of the environment variables that hold it. A stored
config never carries a value."""

from __future__ import annotations

import os
import typing as t

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    model_validator,
)

from ..errors.secret import MissingSecretError, SecretError


class Secret(BaseModel):
    """What a server or an agent needs to know who we are. Only the names in
    ``keys`` are stored; each value is looked up when it is used."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    type: t.Literal["bearer", "api_key", "env"]  # bearer: Authorization; api_key: ``header``; env: a process
    keys: list[str] = Field(min_length=1)  # names of environment variables
    header: str | None = None  # where an api_key goes, e.g. "x-api-key"
    _passed: dict[str, str] = PrivateAttr(default_factory=dict[str, str])  # values given in code: never stored

    @model_validator(mode="wrap")
    @classmethod
    def _split(cls, data: t.Any, handler: ModelWrapValidatorHandler[t.Self]) -> t.Self:
        """``keys={"NAME": "value"}`` in code: the names are kept as ``keys``,
        the values apart, where no stored config reaches them."""
        # 1. One already made keeps what it holds.
        if isinstance(data, cls):
            return handler(data)
        # 2. The values, when they came with the names, are taken apart.
        passed: dict[str, str] = {}
        if isinstance(data, dict):
            given = t.cast("dict[str, t.Any]", data)
            keys = given.get("keys")
            if isinstance(keys, dict):
                named = t.cast("dict[str, str | None]", keys)
                passed = {name: value for name, value in named.items() if value}
                data = {**given, "keys": list(named)}
        secret = handler(data)
        secret._passed = passed
        return secret

    @model_validator(mode="after")
    def _one_way(self) -> t.Self:
        if self.type != "env" and len(self.keys) != 1:
            raise SecretError("A bearer or api_key secret has exactly one key.")
        if (self.type == "api_key") != bool(self.header):
            raise SecretError('type="api_key" needs a header; the others take none.')
        return self

    def values(self, given: t.Mapping[str, str] | None = None) -> dict[str, str]:
        """Each value, read now: what was given for this call, else what was
        passed in code, else the environment."""
        given = given or {}
        found = {name: given.get(name) or self._passed.get(name) or os.getenv(name) for name in self.keys}
        missing = [name for name, value in found.items() if not value]
        if missing:
            raise MissingSecretError(missing)
        return {name: value for name, value in found.items() if value}

    def headers(self, given: t.Mapping[str, str] | None = None) -> dict[str, str]:
        """The header that carries the secret."""
        if self.type == "env":
            raise SecretError("An env secret goes to a process, never in a header.")
        (value,) = self.values(given).values()
        if self.type == "bearer":
            return {"Authorization": f"Bearer {value}"}
        return {t.cast("str", self.header): value}


__all__ = ["MissingSecretError", "Secret", "SecretError"]
