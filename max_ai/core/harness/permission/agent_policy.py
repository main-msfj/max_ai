"""Who may do what with one agent: the policy of whoever owns it and what its
user chose. The agent reads no store: the host loads each YAML and saves what changes."""

from __future__ import annotations

import typing as t

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ....errors.harness import UserPermissionsError
from ....types.permission import PermissionMode
from .policy import PermissionPolicy

RuleKind = t.Literal["allow", "ask", "deny"]


class UserPermissions(BaseModel):
    """What one user chose: their mode and their own rules."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    mode: PermissionMode = PermissionMode.ASK  # what a user who chose nothing starts in
    allow: list[str] = Field(default_factory=list[str])
    ask: list[str] = Field(default_factory=list[str])
    deny: list[str] = Field(default_factory=list[str])

    @classmethod
    def from_yaml(cls, text: str) -> t.Self:
        """What a user's YAML holds; an empty text is a user who chose nothing."""
        try:
            given: t.Any = yaml.safe_load(text) or {}
            return cls.model_validate(given)
        except (yaml.YAMLError, ValidationError) as error:
            raise UserPermissionsError(str(error)) from error

    def to_yaml(self) -> str:
        """Only what is not a default: a user who chose nothing is an empty text."""
        kept = self.model_dump(mode="json", exclude_defaults=True)
        return yaml.safe_dump(kept, sort_keys=False) if kept else ""

    def add(self, kind: RuleKind, rule: str) -> None:
        """Keep ``rule`` in the list ``kind``; no error when it is already there."""
        rules: list[str] = getattr(self, kind)
        if rule not in rules:
            rules.append(rule)

    def drop(self, kind: RuleKind, rule: str) -> None:
        """Take ``rule`` out of the list ``kind``; no error when it is not there."""
        rules: list[str] = getattr(self, kind)
        if rule in rules:
            rules.remove(rule)


class AgentPolicy(BaseModel):
    """What an agent checks its tool calls with. Each part is an object or the
    YAML text of one. Never stored with the agent: the host gives it each time."""

    policy: PermissionPolicy = Field(default_factory=PermissionPolicy.load)  # ours or the company's
    permission: UserPermissions = Field(default_factory=UserPermissions)  # the user's; dies with the agent unless saved

    @field_validator("policy", mode="before")
    @classmethod
    def _policy(cls, value: t.Any) -> t.Any:
        # None: the harness's own. A text: YAML.
        if value is None:
            return PermissionPolicy.load()
        return PermissionPolicy.from_yaml(value) if isinstance(value, str) else value

    @field_validator("permission", mode="before")
    @classmethod
    def _permission(cls, value: t.Any) -> t.Any:
        # None: a user who chose nothing yet. A text: YAML.
        if value is None:
            return UserPermissions()
        return UserPermissions.from_yaml(value) if isinstance(value, str) else value

    @property
    def mode(self) -> PermissionMode:
        """The policy's when it sets one: it always wins. Else the user's."""
        return self.policy.mode or self.permission.mode


__all__ = ["AgentPolicy", "RuleKind", "UserPermissions"]
