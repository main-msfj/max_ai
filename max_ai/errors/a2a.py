"""Errors for calling remote agents over A2A."""


class A2AError(Exception):
    """Base exception for A2A errors."""


class A2AConfigError(A2AError, ValueError):
    """Raised when the configuration of a remote agent is invalid."""


class A2AAgentError(A2AError):
    """A remote agent could not be reached, or what it said cannot be used."""
