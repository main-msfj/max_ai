"""The policy of an agent: whoever owns it and what its user chose, each from its YAML."""

from __future__ import annotations

import pytest

from max_ai.core.harness.permission import (
    Action,
    AgentPolicy,
    PermissionPolicy,
    Permissions,
    UserPermissions,
)
from max_ai.errors.harness import PermissionPolicyError, UserPermissionsError
from max_ai.types.permission import PermissionMode

ASK, AUTO, ALWAYS = PermissionMode.ASK, PermissionMode.AUTO, PermissionMode.ALWAYS_APPROVE


def test_a_users_yaml_is_read_and_written_back_with_only_what_they_chose():
    # 1. Nothing chosen: an empty text both ways, and the mode is ask.
    nobody = UserPermissions.from_yaml("")
    assert nobody.mode is ASK and nobody.to_yaml() == ""
    # 2. What a user chose comes back the same.
    text = "mode: auto\nallow:\n- read_file\n- bash(git status:*)\ndeny:\n- bash(curl:*)\n"
    ana = UserPermissions.from_yaml(text)
    assert (ana.mode, ana.allow, ana.ask, ana.deny) == (
        AUTO, ["read_file", "bash(git status:*)"], [], ["bash(curl:*)"],
    )
    assert ana.to_yaml() == text


@pytest.mark.parametrize("text", ["mode: sometimes", "allow: read_file", "rules: []", "- a\n- b", "a: [b"])
def test_a_users_yaml_that_cannot_be_read_says_so(text):
    with pytest.raises(UserPermissionsError):
        UserPermissions.from_yaml(text)


def test_a_rule_is_kept_once_and_dropped_without_error():
    ana = UserPermissions()
    ana.add("allow", "bash(pytest -q)")
    ana.add("allow", "bash(pytest -q)")
    assert ana.allow == ["bash(pytest -q)"]
    ana.drop("allow", "bash(pytest -q)")
    ana.drop("allow", "bash(pytest -q)")
    assert ana.allow == []


def test_each_part_of_the_policy_is_an_object_its_yaml_or_nothing():
    # 1. Nothing given: the harness's own policy and a user who chose nothing.
    plain = AgentPolicy()
    assert plain.policy == PermissionPolicy.load() and plain.permission == UserPermissions()
    assert AgentPolicy(policy=None, permission=None) == plain
    # 2. The YAML of each, as a host downloads it.
    company = "mode: always-approve\ndenied_tools: [write_file]\n"  # only what it adds to ours
    given = AgentPolicy(policy=company, permission="mode: ask\nallow:\n- read_file\n")
    assert given.policy.mode is ALWAYS and given.permission.allow == ["read_file"]
    assert given.policy.denied_tools == ["write_file"] and given.policy.deny == plain.policy.deny
    # 3. The policy's mode wins over what the user chose.
    assert given.mode is ALWAYS
    # 4. An object given is the one kept: what the host holds is what the agent changes.
    ana = UserPermissions(mode=AUTO)
    assert AgentPolicy(permission=ana).permission is ana


def test_a_policy_that_is_wrong_is_refused_also_from_a_text():
    with pytest.raises(PermissionPolicyError, match="the policy given"):
        PermissionPolicy.from_yaml("mode: sometimes\n")


def test_a_tool_the_policy_denies_never_runs_whatever_the_user_allows():
    policy = PermissionPolicy.load().model_copy(update={"denied_tools": ["write_file"]})
    rules = Permissions(policy, UserPermissions(allow=["write_file", "read_file"]))
    denied = rules.decide("write_file", {"path": "notes.md", "content": "x"})
    assert denied.action is Action.DENY and "write_file" in denied.reason
    assert rules.decide("read_file", {"path": "notes.md"}).action is Action.ALLOW
    # "Always allow" is not offered for it either.
    assert not rules.can_be_kept("write_file", {"path": "notes.md"})


def test_a_rule_kept_in_the_middle_of_a_turn_counts_at_once():
    ana = UserPermissions()
    rules = Permissions(rules=ana)
    assert rules.decide("bash", {"command": "make test"}).action is Action.NONE
    ana.add("allow", "bash(make test)")
    assert rules.decide("bash", {"command": "make test"}).action is Action.ALLOW
