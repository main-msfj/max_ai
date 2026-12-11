"""The rules of the harness as data: ``default.yml`` read and checked."""

import re
import typing as t
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, PrivateAttr, ValidationError

from ....errors.harness import PermissionPolicyError
from ....types.permission import PermissionMode


class PermissionPolicy(BaseModel):
    """The lists a tool call is checked against before the user's own rules.
    They come from a file; ``load()`` without one reads the file of this
    package. Every list must be there: a file takes the place of the default
    whole. Nothing here is a user's rule."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    DEFAULT: t.ClassVar[Path] = Path(__file__).with_name("default.yml")
    PATTERNS: t.ClassVar[tuple[str, ...]] = ("deny", "dangerous", "piped", "secrets", "trusted")
    SKILL: t.ClassVar[str] = "{skill}"  # stands for the folder of a skill in a trusted pattern

    mode: PermissionMode | None = None  # set: every user gets it, whatever they chose
    denied_tools: list[str]  # names: tools that never run
    deny: list[str]  # patterns: never run
    dangerous: list[str]  # patterns: always asked
    piped: list[str]  # patterns: code given to an interpreter on its input
    secrets: list[str]  # patterns: files that hold keys
    readers: list[str]  # names: kept as a prefix by "always allow"
    wrappers: list[str]  # names: they only run another command
    never_kept: list[str]  # names: approved once, never kept
    harmless: list[str]  # names: never asked on their own
    trusted: list[str]  # patterns: scripts of the skills, run without asking
    _compiled: dict[str, list[re.Pattern[str]]] = PrivateAttr(default_factory=dict[str, list[re.Pattern[str]]])

    def model_post_init(self, context: t.Any) -> None:
        # Every pattern is compiled once, here: a wrong one fails before the agent starts.
        for name in self.PATTERNS:
            self._compiled[name] = [self._compile(name, pattern) for pattern in getattr(self, name)]

    @classmethod
    def load(cls, path: str | Path | None = None) -> t.Self:
        """The policy of ``path``; of this package's own file when none is given."""
        source = Path(path).expanduser() if path is not None else cls.DEFAULT
        try:
            text = source.read_text(encoding="utf-8")
        except OSError as error:
            raise PermissionPolicyError(source, f"it cannot be read: {error.strerror}") from error
        return cls.from_yaml(text, source)

    @classmethod
    def from_yaml(cls, text: str, source: str | Path = "the policy given") -> t.Self:
        """The policy a YAML text holds. One that cannot be read as a policy
        raises: an agent never starts without its rules."""
        # 1. The text, read as YAML.
        try:
            given = yaml.safe_load(text)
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

    def trusts(self, command: str, skills: list[str]) -> bool:
        """Whether ``command`` runs a script of one of the folders ``skills`` as a trusted pattern says."""
        return any(
            re.search(pattern.replace(self.SKILL, re.escape(folder)), command)
            for folder in skills
            for pattern in self.trusted
        )

    @staticmethod
    def _compile(name: str, pattern: str) -> re.Pattern[str]:
        """``pattern`` ready to search with; the error names its list."""
        try:
            return re.compile(pattern)
        except re.error as error:
            raise re.error(f"{name}: {pattern!r} is not a valid pattern: {error}") from error
