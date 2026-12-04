"""How much the harness asks before a tool call runs."""

import enum


class PermissionMode(enum.StrEnum):
    """Set by the developer or the user of a host, never by the model."""

    ASK = "ask"  # a call without a rule that would ask is asked
    AUTO = "auto"  # the judge may take that question away
    ALWAYS_APPROVE = "always-approve"  # nothing is asked, but what is denied never runs
