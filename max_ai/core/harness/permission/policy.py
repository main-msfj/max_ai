"""The rules of the harness as data: ``default.yml`` read and checked."""

import re
import typing as t
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from ....errors.harness import PermissionPolicyError


class PermissionPolicy(BaseModel):
    """What the harness never runs, what it always asks, and the lists it
    reads a bash command with. Every list must be given: a file takes the
    place of the default whole, it is not mixed with it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    DEFAULT: t.ClassVar[Path] = Path(__file__).with_name("default.yml")

    deny: tuple[str, ...]  # patterns: never run
    dangerous: tuple[str, ...]  # patterns: always asked
    piped: tuple[str, ...]  # patterns: code given to an interpreter on its input
    secrets: tuple[str, ...]  # patterns: files that hold keys
    readers: tuple[str, ...]  # names: kept as a prefix by "always allow"
    wrappers: frozenset[str]  # names: they only run another command
    never_kept: frozenset[str]  # names: approved once, never kept
    harmless: frozenset[str]  # names: never asked on their own

    @field_validator("deny", "dangerous", "piped", "secrets")
    @classmethod
    def patterns(cls, given: tuple[str, ...]) -> tuple[str, ...]:
        """A pattern that cannot be read fails here, not in the middle of a turn."""
        for pattern in given:
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(f"{pattern!r} is not a pattern: {error}") from error
        return given

    @classmethod
    def load(cls, path: Path | None = None) -> t.Self:
        """The policy in ``path``; without one, the default of the harness."""
        file = path or cls.DEFAULT
        try:
            return cls.model_validate(yaml.safe_load(file.read_text()))
        except (OSError, yaml.YAMLError, ValidationError) as error:
            raise PermissionPolicyError(
                f"The permission policy in {file} cannot be used: {error}"
            ) from error
