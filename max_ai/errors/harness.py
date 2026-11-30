"""Errors of the harness."""


class HarnessError(ValueError):
    """An agent that breaks a rule of the harness; the text says how to fix it."""


class PermissionPolicyError(HarnessError):
    """The file of the harness's own rules is missing or wrong: no agent starts without them."""

    def __init__(self, source: object, reason: str) -> None:
        super().__init__(f"The permission policy in {source} cannot be used: {reason}")
