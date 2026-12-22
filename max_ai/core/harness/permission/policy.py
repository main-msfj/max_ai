"""The policy of the harness as data: ``default.yml`` read and checked,
with what a company's own file adds to it."""

import json
import re
import typing as t
from collections.abc import Mapping
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from ....errors.harness import PermissionPolicyError
from ....types.permission import PermissionMode


class DenyGroup(BaseModel):
    """Calls that never run, and why, in words for the model and the user."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    why: str
    commands: list[str] = Field(default_factory=list[str])  # patterns: each command of a bash call
    names: list[str] = Field(default_factory=list[str])  # patterns: the command or path of any tool


class PermissionPolicy(BaseModel):
    """What a tool call is checked against before the user's own rules, and
    the lists a bash command is read with. ``load()`` reads the file of this
    package; a file given to it only adds: groups of its own to ``deny`` and
    more entries to the other lists. Nothing here is a user's rule."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    DEFAULT: t.ClassVar[Path] = Path(__file__).with_name("default.yml")
    DENY: t.ClassVar[str] = "deny"
    SKILL: t.ClassVar[str] = "{skill}"  # stands for the folder of a skill in a trusted pattern
    REDACTED: t.ClassVar[str] = "<redacted:{name}>"  # what the model reads in place of a key
    SECRET_MIN_CHARS: t.ClassVar[int] = 8  # a shorter value (1, true, dev) is in any text
    WHY_OURS: t.ClassVar[str] = "the group {name} of deny is the harness's own: give yours another name"

    FIXED: t.ClassVar[tuple[str, ...]] = ("listers", "harmless")  # adding to them would let run what is denied or asked
    WHY_FIXED: t.ClassVar[str] = "{name} is the harness's own and takes no more: to let a command run, use allow"

    mode: PermissionMode | None = None  # set: every user gets it, whatever they chose
    denied_tools: list[str]  # names: tools that never run
    deny: dict[str, DenyGroup]  # by group: never run
    secret_names: list[str]  # patterns: names of variables whose value is hidden in results
    trusted: list[str]  # patterns: scripts of the skills, run without asking
    allow: list[str]  # first words of a command: run without asking and without the judge
    readers: list[str]  # names: kept as a prefix by "always allow"
    wrappers: list[str]  # names: they only run another command
    never_kept: list[str]  # names: approved once, never kept
    harmless: list[str]  # names: never asked on their own
    listers: list[str]  # names: they only show a file's name
    _commands: dict[str, list[re.Pattern[str]]] = PrivateAttr(default_factory=dict[str, list[re.Pattern[str]]])
    _names: dict[str, list[re.Pattern[str]]] = PrivateAttr(default_factory=dict[str, list[re.Pattern[str]]])

    def model_post_init(self, context: t.Any) -> None:
        # Every pattern is compiled once, here: a wrong one fails before the agent starts.
        for name, group in self.deny.items():
            self._commands[name] = [self._compile(name, pattern) for pattern in group.commands]
            self._names[name] = [self._compile(name, pattern) for pattern in group.names]
        for pattern in self.trusted:
            self._compile("trusted", pattern.replace(self.SKILL, "skill"))
        for pattern in self.secret_names:
            self._compile("secret_names", pattern)

    @classmethod
    def load(cls, path: str | Path | None = None) -> t.Self:
        """The policy of the harness, with what the file ``path`` adds to it."""
        if path is None:
            return cls.from_yaml("")
        source = Path(path).expanduser()
        return cls.from_yaml(cls._text(source), source)

    @classmethod
    def from_yaml(cls, text: str, source: str | Path = "the policy given") -> t.Self:
        """The policy of the harness, with what a YAML text adds to it. One
        that cannot be read as a policy raises: an agent never starts
        without its rules."""
        # 1. Ours, then the text given: both read as YAML.
        ours = cls._read(cls._text(cls.DEFAULT), cls.DEFAULT)
        given = cls._read(text, source)
        # 2. What is given only adds: a group of its own, more entries in a list.
        for name, value in given.items():
            if name in cls.FIXED:
                raise PermissionPolicyError(source, cls.WHY_FIXED.format(name=name))
            if name == cls.DENY and isinstance(value, dict):
                taken = sorted(set(t.cast("dict[str, t.Any]", value)) & set(ours[cls.DENY]))
                if taken:
                    raise PermissionPolicyError(source, cls.WHY_OURS.format(name=taken[0]))
                ours[cls.DENY] = {**ours[cls.DENY], **value}
            elif isinstance(value, list) and isinstance(ours.get(name), list):
                ours[name] = [*ours[name], *(entry for entry in t.cast("list[t.Any]", value) if entry not in ours[name])]
            else:
                ours[name] = value
        # 3. Its lists: no other than ours, every pattern one that compiles.
        try:
            return cls.model_validate(ours)
        except (ValidationError, re.error) as error:
            raise PermissionPolicyError(source, str(error)) from error

    def forbids(self, target: str, commands: list[str], listed: bool) -> str | None:
        """Why a call never runs; None when no group of deny names it.
        ``commands`` are the ones a bash call really runs; ``listed``: the
        call only shows names, so the ``names`` patterns let it be."""
        for name, group in self.deny.items():
            named = not listed and any(pattern.search(target) for pattern in self._names[name])
            if named or any(pattern.search(command) for pattern in self._commands[name] for command in commands):
                return group.why
        return None

    def secret(self, name: str) -> bool:
        """Whether the variable ``name`` holds a key, by its name."""
        return any(re.search(pattern, name) for pattern in self.secret_names)

    def hide(self, text: str, variables: Mapping[str, str]) -> str:
        """``text`` without the values of the keys in ``variables``: each one
        becomes its name. Only the exact values, of the variables named as a key."""
        secrets = {
            name: value for name, value in variables.items()
            if self.secret(name) and len(value) >= self.SECRET_MIN_CHARS
        }
        # The longest first: one key may be the start of another.
        for name, value in sorted(secrets.items(), key=lambda item: -len(item[1])):
            # Also as JSON writes it: a quote or a backslash in the key is escaped there.
            for written in (value, json.dumps(value, ensure_ascii=False)[1:-1]):
                text = text.replace(written, self.REDACTED.format(name=name))
        return text

    @staticmethod
    def _text(source: Path) -> str:
        """What the file ``source`` holds."""
        try:
            return source.read_text(encoding="utf-8")
        except OSError as error:
            raise PermissionPolicyError(source, f"it cannot be read: {error.strerror}") from error

    @staticmethod
    def _read(text: str, source: str | Path) -> dict[str, t.Any]:
        """``text`` as YAML: names with their values; an empty text is nothing."""
        try:
            given: t.Any = yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise PermissionPolicyError(source, f"it is not valid YAML: {error}") from error
        if given is None:
            return {}
        if not isinstance(given, dict):
            raise PermissionPolicyError(source, "it must be a list of names with their values")
        return t.cast("dict[str, t.Any]", given)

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
