"""The rules of the harness, read from a file and checked."""

from pathlib import Path

import pytest
import yaml

from max_ai.core.harness.permission import PermissionPolicy
from max_ai.errors.harness import PermissionPolicyError


def written(folder: Path, **changes: object) -> Path:
    """The default policy with ``changes``, written to a file of its own."""
    rules = yaml.safe_load(PermissionPolicy.DEFAULT.read_text()) | changes
    file = folder / "policy.yml"
    file.write_text(yaml.safe_dump(rules))
    return file


def test_the_default_policy_loads_with_its_ten_lists_and_sets_no_mode():
    policy = PermissionPolicy.load()
    assert set(PermissionPolicy.model_fields) == {
        "mode", "denied_tools",
        "deny", "dangerous", "piped", "secrets", "readers", "wrappers", "never_kept", "harmless", "trusted",
    }
    assert policy.mode is None and policy.denied_tools == []
    assert "^rm\\b" in policy.dangerous and "timeout" in policy.wrappers and "cd" in policy.harmless


def test_a_given_file_takes_the_place_of_the_default_whole(tmp_path: Path):
    policy = PermissionPolicy.load(written(tmp_path, dangerous=["^rm\\b"], readers=[]))
    assert policy.dangerous == ["^rm\\b"] and policy.readers == []


@pytest.mark.parametrize(
    "changes",
    [
        {"extra": ["x"]},  # a list the harness does not know
        {"dangerous": ["(never closed"]},  # not a pattern
        {"readers": "ls"},  # not a list
    ],
)
def test_a_wrong_policy_is_refused(tmp_path: Path, changes: dict[str, object]):
    with pytest.raises(PermissionPolicyError):
        PermissionPolicy.load(written(tmp_path, **changes))


def test_a_policy_without_one_of_its_lists_is_refused(tmp_path: Path):
    file = tmp_path / "policy.yml"
    file.write_text("dangerous: []\n")
    with pytest.raises(PermissionPolicyError):
        PermissionPolicy.load(file)


def test_a_missing_or_unreadable_file_is_refused(tmp_path: Path):
    with pytest.raises(PermissionPolicyError):
        PermissionPolicy.load(tmp_path / "nowhere.yml")
    broken = tmp_path / "broken.yml"
    broken.write_text("dangerous: [\n")
    with pytest.raises(PermissionPolicyError):
        PermissionPolicy.load(broken)


def test_a_file_that_is_not_names_with_their_lists_is_refused(tmp_path: Path):
    file = tmp_path / "policy.yml"
    file.write_text("- just\n- a list\n")
    with pytest.raises(PermissionPolicyError, match="names with their values"):
        PermissionPolicy.load(file)


def test_the_error_names_the_list_and_the_pattern_that_is_wrong(tmp_path: Path):
    with pytest.raises(PermissionPolicyError, match="dangerous: '\\(never closed'"):
        PermissionPolicy.load(written(tmp_path, dangerous=["(never closed"]))


def test_a_list_of_patterns_is_asked_by_its_name():
    policy = PermissionPolicy.load()
    assert policy.matches("dangerous", "rm -rf build") and not policy.matches("dangerous", "ls")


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
