"""Layout only knows the shape of ``.agent/``; it never touches the disk."""

import shutil
import time

import pytest

from max_ai.base.layout import SCRIPT, Layout


def test_everything_hangs_from_agent_inside_the_base():
    layout = Layout("/home/agent")
    assert str(layout.root) == "/home/agent/.agent"
    assert str(layout.settings) == "/home/agent/.agent/setting.json"
    assert str(layout.skills) == "/home/agent/.agent/skills"
    assert str(layout.workspace) == "/home/agent/.agent/workspace"
    assert str(layout.tmp) == "/home/agent/.agent/tmp"
    assert str(layout.lock) == "/home/agent/.agent/.lock"


def test_building_a_layout_creates_nothing(tmp_path):
    Layout(str(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_the_skeleton_names_the_folders_and_the_first_settings():
    skeleton = Layout("/x").skeleton()
    assert skeleton["folders"] == [
        "/x/.agent/skills", "/x/.agent/workspace", "/x/.agent/tmp", "/x/.agent/tasks",
    ]
    assert skeleton["settings"] == "/x/.agent/setting.json"
    assert skeleton["content"] == {"skills": {}}


def test_the_script_uses_only_the_standard_library():
    compile(SCRIPT, "script.py", "exec")
    imports = {line.split()[1] for line in SCRIPT.splitlines() if line.startswith("import ")}
    assert imports <= {
        "__future__", "base64", "contextlib", "fcntl", "hashlib", "json", "os", "select", "shutil", "signal",
        "subprocess", "sys", "tarfile", "tempfile", "time", "typing",
    }


def test_a_command_whose_folder_is_gone_before_its_pid_is_written_is_killed(tmp_path, monkeypatch):
    from max_ai.base.layout import script

    folder, marker = tmp_path / "task", tmp_path / "late"
    folder.mkdir()
    put = script.put

    def late(where, name, value, once=False):
        if name == "pid":
            shutil.rmtree(folder)  # dropped while the watcher was slow
        put(where, name, value, once)

    monkeypatch.setattr(script, "put", late)
    monkeypatch.chdir(tmp_path)
    start = time.monotonic()
    with pytest.raises(FileNotFoundError):  # how it ended has nowhere to go either
        script.watch(str(folder), f"sleep 1; touch {marker}", str(tmp_path), 30, 1000)
    assert time.monotonic() - start < 0.9
    time.sleep(1.2)
    assert not marker.exists()
