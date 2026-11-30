"""The rules of the harness as data: ``default.yml`` read and checked."""

import re
import typing as t
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, PrivateAttr, ValidationError

from ....errors.harness import PermissionPolicyError


class PermissionPolicy(BaseModel):
    """The lists a tool call is checked against before the user's own rules.
    They come from a file; ``load()`` without one reads the file of this
    package. Every list must be there: a file takes the place of the default
    whole. Nothing here is a user's rule."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    DEFAULT: t.ClassVar[Path] = Path(__file__).with_name("default.yml")
    PATTERNS: t.ClassVar[tuple[str, ...]] = ("deny", "dangerous", "piped", "secrets")

    deny: tuple[str, ...]  # patterns: never run
    dangerous: tuple[str, ...]  # patterns: always asked
    piped: tuple[str, ...]  # patterns: code given to an interpreter on its input
    secrets: tuple[str, ...]  # patterns: files that hold keys
    readers: tuple[str, ...]  # names: kept as a prefix by "always allow"
    wrappers: frozenset[str]  # names: they only run another command
    never_kept: frozenset[str]  # names: approved once, never kept
    harmless: frozenset[str]  # names: never asked on their own
    _compiled: dict[str, list[re.Pattern[str]]] = PrivateAttr(default_factory=dict[str, list[re.Pattern[str]]])

    def model_post_init(self, context: t.Any) -> None:
        # Every pattern is compiled once, here: a wrong one fails before the agent starts.
        for name in self.PATTERNS:
            self._compiled[name] = [self.compiled(name, pattern) for pattern in getattr(self, name)]

    @classmethod
    def load(cls, path: str | Path | None = None) -> t.Self:
        """The policy of ``path``; of this package's own file when none is
        given. A file that cannot be read as a policy raises: an agent never
        starts without its rules."""
        source = Path(path).expanduser() if path is not None else cls.DEFAULT
        # 1. The file, read as YAML.
        try:
            given = yaml.safe_load(source.read_text(encoding="utf-8"))
        except OSError as error:
            raise PermissionPolicyError(source, f"it cannot be read: {error.strerror}") from error
        except yaml.YAMLError as error:
            raise PermissionPolicyError(source, f"it is not valid YAML: {error}") from error
        if not isinstance(given, dict):
            raise PermissionPolicyError(source, "it must be a list of names with their values")
        # 2. Its lists: all of them, no other, every pattern one that compiles.
        try:
            return cls.model_validate(given)
        except (ValidationError, re.error) as error:
            raise PermissionPolicyError(source, str(error)) from error

    def matches(self, name: str, text: str) -> bool:
        """Whether one of the patterns of the list ``name`` is found in ``text``."""
        return any(pattern.search(text) for pattern in self._compiled[name])

    @staticmethod
    def compiled(name: str, pattern: str) -> re.Pattern[str]:
        """``pattern`` ready to search with; the error names its list."""
        try:
            return re.compile(pattern)
        except re.error as error:
            raise re.error(f"{name}: {pattern!r} is not a valid pattern: {error}") from error
