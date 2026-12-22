"""The rules of the harness, read from a file and checked."""

from pathlib import Path

import pytest
import yaml

from max_ai.core.harness.permission import PermissionPolicy
from max_ai.errors.harness import PermissionPolicyError


def written(folder: Path, **added: object) -> Path:
    """A company's file: only what it adds to the policy of the harness."""
    file = folder / "policy.yml"
    file.write_text(yaml.safe_dump(added))
    return file


def test_the_default_policy_loads_with_its_lists_and_sets_no_mode():
    policy = PermissionPolicy.load()
    assert set(PermissionPolicy.model_fields) == {
        "mode", "denied_tools", "deny", "trusted", "allow", "secret_names",
        "readers", "wrappers", "never_kept", "harmless", "listers",
    }
    assert policy.mode is None and policy.denied_tools == []
    assert set(policy.deny) == {"machine", "everything", "harness", "key_files", "variables", "staying"}
    assert all(group.why for group in policy.deny.values())
    assert "timeout" in policy.wrappers and "cd" in policy.harmless and "ls" in policy.listers


def test_a_given_file_only_adds_to_the_policy_of_the_harness(tmp_path: Path):
    ours = PermissionPolicy.load()
    group = {"why": "it publishes to the outside", "commands": ["^npm\\s+publish\\b"]}
    policy = PermissionPolicy.load(written(
        tmp_path, mode="always-approve", denied_tools=["write_file"], deny={"publishing": group},
        wrappers=["firejail", "timeout"], readers=["bat"],
    ))
    # 1. Its own group, tools and names are added.
    assert policy.forbids("npm publish", ["npm publish"], False) == "it publishes to the outside"
    assert policy.mode == "always-approve" and policy.denied_tools == ["write_file"]
    assert policy.wrappers == [*ours.wrappers, "firejail"] and policy.readers == [*ours.readers, "bat"]
    # 2. Nothing of ours is gone.
    assert set(ours.deny) < set(policy.deny) and policy.forbids("sudo ls", ["sudo ls"], False)
    assert policy.harmless == ours.harmless and policy.trusted == ours.trusted


@pytest.mark.parametrize("added", [{"listers": ["cat"]}, {"harmless": ["rm"]}])
def test_a_file_cannot_loosen_the_deny_with_our_lists(tmp_path: Path, added):
    # With cat as a lister, ``cat .env`` would run.
    with pytest.raises(PermissionPolicyError, match="takes no more"):
        PermissionPolicy.load(written(tmp_path, **added))


def test_a_file_cannot_take_a_group_of_the_harness_away(tmp_path: Path):
    empty = {"why": "nothing", "commands": []}
    with pytest.raises(PermissionPolicyError, match="the harness's own"):
        PermissionPolicy.load(written(tmp_path, deny={"machine": empty}))
    # An empty file, or an empty list, takes nothing away either.
    assert PermissionPolicy.from_yaml("") == PermissionPolicy.load()
    assert PermissionPolicy.from_yaml("readers: []\ndeny: {}\n") == PermissionPolicy.load()


@pytest.mark.parametrize(
    "added",
    [
        {"extra": ["x"]},  # a list the harness does not know
        {"dangerous": ["^rm"]},  # a list it no longer has
        {"deny": {"mine": {"why": "x", "commands": ["(never closed"]}}},  # not a pattern
        {"deny": {"mine": {"commands": ["^x"]}}},  # a group that does not say why
        {"deny": ["^x"]},  # not groups
        {"readers": "ls"},  # not a list
    ],
)
def test_a_wrong_policy_is_refused(tmp_path: Path, added: dict[str, object]):
    with pytest.raises(PermissionPolicyError):
        PermissionPolicy.load(written(tmp_path, **added))


def test_a_missing_or_unreadable_file_is_refused(tmp_path: Path):
    with pytest.raises(PermissionPolicyError):
        PermissionPolicy.load(tmp_path / "nowhere.yml")
    broken = tmp_path / "broken.yml"
    broken.write_text("readers: [\n")
    with pytest.raises(PermissionPolicyError):
        PermissionPolicy.load(broken)


def test_a_file_that_is_not_names_with_their_lists_is_refused(tmp_path: Path):
    file = tmp_path / "policy.yml"
    file.write_text("- just\n- a list\n")
    with pytest.raises(PermissionPolicyError, match="names with their values"):
        PermissionPolicy.load(file)


def test_the_error_names_the_group_and_the_pattern_that_is_wrong(tmp_path: Path):
    group = {"why": "x", "names": ["(never closed"]}
    with pytest.raises(PermissionPolicyError, match="mine: '\\(never closed'"):
        PermissionPolicy.load(written(tmp_path, deny={"mine": group}))


def test_a_call_is_forbidden_by_its_commands_or_by_what_it_names():
    policy = PermissionPolicy.load()
    # 1. A command: only one the call really runs counts.
    assert policy.forbids("sudo ls", ["sudo ls"], False) == policy.deny["machine"].why
    assert policy.forbids("echo sudo", ["echo sudo"], False) is None
    # 2. A name, in any tool; a call that only shows names is let be.
    assert policy.forbids("cat .env", ["cat .env"], False) == policy.deny["key_files"].why
    assert policy.forbids("ls .env", ["ls .env"], True) is None


def test_the_policy_cannot_be_changed_once_read():
    with pytest.raises(Exception, match="frozen"):
        PermissionPolicy.load().harmless = []


@pytest.mark.parametrize(
    ("command", "trusted"),
    [
        ("python3 /ws/.agent/skills/xlsx/render.py a.csv", True),
        ("python /ws/.agent/skills/xlsx/render.py", True),
        ("timeout 30 python3 /ws/.agent/skills/xlsx/render.py", False),
        ("python3 /ws/script.py", False),
        ("python3 /ws/.agent/skills/../../x.py", False),
        ('python3 -c "import os"', False),
        ("python3 /ws/.agent/skills/xlsx/render.sh", False),
        ("python3 /ws/.agent/skills/pdf/old.py", False),
        # What bash would turn into "..": the path is not read as written.
        (r"python3 /ws/.agent/skills/xlsx/\.\./pdf/old.py", False),
        ("python3 /ws/.agent/skills/xlsx/'.''.'/pdf/old.py", False),
        ("python3 /ws/.agent/skills/xlsx/{.,}.{.,}/pdf/old.py", False),
        ("python3 /ws/.agent/skills/xlsx/sub/my-script_2.py", True),
    ],
)
def test_only_a_python_script_inside_the_folder_of_a_given_skill_is_trusted(command: str, trusted: bool):
    assert PermissionPolicy.load().trusts(command, ["/ws/.agent/skills/xlsx"]) is trusted


def test_a_bad_trusted_pattern_does_not_load(tmp_path: Path):
    with pytest.raises(PermissionPolicyError):
        PermissionPolicy.load(written(tmp_path, trusted=["("]))
