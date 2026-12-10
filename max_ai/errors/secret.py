"""Errors of a secret."""


class SecretError(ValueError):
    """A secret that is badly written."""


class MissingSecretError(SecretError):
    """A value the secret names was found nowhere."""

    def __init__(self, names: list[str]) -> None:
        self.names = names
        super().__init__(f"not set: {', '.join(names)}")
