"""Why an MCP server or a remote agent could not be used, for who shows it."""

from __future__ import annotations

import enum
import typing as t

import httpx
import httpx2

from ..errors.secret import MissingSecretError


class ConnectionProblem(enum.StrEnum):
    """What the user can do about it depends on which one it is."""

    MISSING_KEY = "missing_key"  # its key was not given: connect it
    KEY_REFUSED = "key_refused"  # the key is wrong or it ended: connect it again
    NOT_REACHED = "not_reached"  # it does not answer: it is tried again later

    @property
    def said(self) -> str:
        """As the model reads it."""
        return {
            self.MISSING_KEY: "its key was not given; the user has to connect it",
            self.KEY_REFUSED: "its key was refused; the user has to connect it again",
            self.NOT_REACHED: "it does not answer",
        }[self]

    @classmethod
    def of(cls, error: BaseException | None) -> ConnectionProblem | None:
        """The problem behind ``error``, looking also at what caused it; None
        when it is not about the connection."""
        if error is None:
            return None
        if isinstance(error, MissingSecretError):
            return cls.MISSING_KEY
        if isinstance(error, (httpx.HTTPStatusError, httpx2.HTTPStatusError)):
            return cls.KEY_REFUSED if error.response.status_code in (401, 403) else cls.NOT_REACHED
        if isinstance(error, (OSError, httpx.TransportError, httpx2.TransportError)):
            return cls.NOT_REACHED
        # Wrapped in another error, or in a group of them.
        inner: list[BaseException | None] = [error.__cause__]
        if isinstance(error, BaseExceptionGroup):
            inner.extend(t.cast("BaseExceptionGroup[BaseException]", error).exceptions)
        return next((problem for one in inner if (problem := cls.of(one)) is not None), None)


__all__ = ["ConnectionProblem"]
