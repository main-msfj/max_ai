"""Background tasks: a command that goes on inside the sandbox after the call that started it."""

import asyncio
import json
import os
import signal
import time
from pathlib import Path

import pytest

from max_ai.base import sandbox as host
from max_ai.base.layout import SCRIPT
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.config import setting
from max_ai.errors.sandbox import SandboxError


async def box(tmp_path) -> LocalSandbox:
    sandbox = LocalSandbox(root=str(tmp_path)).bind("user-1")
    await sandbox.prepare()
    return sandbox


async def ended(folder: Path, seconds: float = 10) -> dict:
    """How the task of ``folder`` ended, once it says so."""
    limit = time.monotonic() + seconds
    while not (folder / "exit").exists():
        assert time.monotonic() < limit, "the task never said how it ended"
        await asyncio.sleep(0.05)
    return json.loads((folder / "exit").read_text())


async def test_a_task_goes_on_after_the_call_and_says_how_it_ended(tmp_path):
    sandbox = await box(tmp_path)
    start = time.monotonic()
    task_id = await sandbox.start_task("s1", "sleep 0.5; echo out; echo err >&2; exit 3", str(tmp_path))
    # The call does not wait for the command.
    assert task_id == "1" and time.monotonic() - start < 0.4
    folder = Path(str(sandbox.layout.tasks)) / "s1" / "1"
    assert json.loads((folder / "command").read_text()).endswith("exit 3")
    assert await ended(folder) == {"reason": "done", "code": 3}
    assert (folder / "output").read_text() == "out\nerr\n"
    assert time.time() - json.loads((folder / "started").read_text()) < 10


async def test_the_cap_ends_a_task_and_all_it_started(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_seconds", 0.5)
    sandbox = await box(tmp_path)
    marker = tmp_path / "late"
    await sandbox.start_task("s1", f"(sleep 1.5; touch {marker}) & echo started; sleep 30", str(tmp_path))
    folder = Path(str(sandbox.layout.tasks)) / "s1" / "1"
    assert await ended(folder) == {"reason": "cap", "code": None}
    assert (folder / "output").read_text() == "started\n"
    # What the command left running died with it.
    await asyncio.sleep(1.5)
    assert not marker.exists()


async def test_each_session_numbers_its_own_tasks(tmp_path):
    sandbox = await box(tmp_path)
    first = await asyncio.gather(*(sandbox.start_task("s1", "true", str(tmp_path)) for _ in range(3)))
    assert sorted(first) == ["1", "2", "3"]
    assert await sandbox.start_task("s2", "true", str(tmp_path)) == "1"
    # It starts where it is told to.
    await sandbox.start_task("s2", "pwd", str(tmp_path / ".agent"))
    folder = Path(str(sandbox.layout.tasks)) / "s2" / "2"
    await ended(folder)
    assert (folder / "output").read_text().strip() == str(tmp_path / ".agent")


async def test_a_task_is_read_while_it_runs_and_after_it_ends(tmp_path):
    sandbox = await box(tmp_path)
    assert await sandbox.tasks("s1") == []
    await sandbox.start_task("s1", "echo one; echo two; sleep 0.6; echo three", str(tmp_path))
    await sandbox.start_task("s1", "exit 4", str(tmp_path))
    await asyncio.sleep(0.3)
    first, second = await sandbox.tasks("s1", lines=1)
    assert (first.id, first.state, first.code, first.output) == ("1", "running", None, "two")
    assert (second.id, second.state, second.code) == ("2", "done", 4)
    await ended(Path(str(sandbox.layout.tasks)) / "s1" / "1")
    # Only the one asked for, with the last lines asked for.
    (only,) = await sandbox.tasks("s1", "1", lines=2)
    assert (only.state, only.code, only.output) == ("done", 0, "two\nthree")
    assert only.command.endswith("echo three") and time.time() - only.started < 10


async def test_stopping_a_task_ends_it_and_all_it_started(tmp_path):
    sandbox = await box(tmp_path)
    marker = tmp_path / "late"
    await sandbox.start_task("s1", f"(sleep 1; touch {marker}) & echo started; sleep 30", str(tmp_path))
    await asyncio.sleep(0.3)
    await sandbox.stop_task("s1", "1")
    (task,) = await sandbox.tasks("s1")
    assert (task.state, task.code, task.output) == ("stopped", None, "started")
    # The watcher does not write over the reason, and what was left running died.
    await asyncio.sleep(1.2)
    assert (await sandbox.tasks("s1"))[0].state == "stopped"
    assert not marker.exists()


async def test_stopping_a_task_that_ended_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_seconds", 0.4)
    sandbox = await box(tmp_path)
    await sandbox.start_task("s1", "exit 2", str(tmp_path))
    await sandbox.start_task("s1", "sleep 30", str(tmp_path))
    for number in ("1", "2"):
        await ended(Path(str(sandbox.layout.tasks)) / "s1" / number)
        await sandbox.stop_task("s1", number)
    done, cap = await sandbox.tasks("s1")
    assert (done.state, done.code, cap.state, cap.code) == ("done", 2, "cap", None)


async def test_a_task_whose_watcher_died_is_lost(tmp_path):
    sandbox = await box(tmp_path)
    await sandbox.start_task("s1", "sleep 30", str(tmp_path))
    folder = Path(str(sandbox.layout.tasks)) / "s1" / "1"
    await asyncio.sleep(0.3)
    command = json.loads((folder / "pid").read_text())
    os.kill(json.loads((folder / "watcher").read_text()), signal.SIGKILL)
    await asyncio.sleep(0.3)
    (task,) = await sandbox.tasks("s1")
    assert task.state == "lost"
    # A lost task is not stopped: its numbers may be someone else's by now.
    await sandbox.stop_task("s1", "1")
    os.kill(command, signal.SIGKILL)
    assert (await sandbox.tasks("s1"))[0].state == "lost"


async def test_a_task_past_its_cap_with_no_end_is_lost(tmp_path):
    sandbox = await box(tmp_path)
    await sandbox.start_task("s1", "sleep 2", str(tmp_path))
    folder = Path(str(sandbox.layout.tasks)) / "s1" / "1"
    # As after a restart: the watcher's number exists, but the cap passed long ago.
    (folder / "started").write_text(json.dumps(time.time() - 10_000))
    assert (await sandbox.tasks("s1"))[0].state == "lost"


async def test_a_task_is_only_reached_from_its_own_session(tmp_path):
    sandbox = await box(tmp_path)
    await sandbox.start_task("s1", "sleep 2", str(tmp_path))
    for task_id in ("7", "../s1/1", "x"):
        with pytest.raises(SandboxError, match="there is no task|leaves"):
            await sandbox.tasks("s2", task_id)
        with pytest.raises(SandboxError, match="there is no task|leaves"):
            await sandbox.stop_task("s2", task_id)
    assert (await sandbox.tasks("s1"))[0].state == "running"
    await sandbox.stop_task("s1", "1")


async def test_a_session_runs_only_so_many_tasks_at_once(tmp_path):
    sandbox = await box(tmp_path)
    for _ in range(setting.harness_task_max):
        await sandbox.start_task("s1", "sleep 30", str(tmp_path))
    with pytest.raises(SandboxError, match="already has 3 background tasks running"):
        await sandbox.start_task("s1", "true", str(tmp_path))
    # Another session has its own count, and room comes back when one ends.
    assert await sandbox.start_task("s2", "true", str(tmp_path)) == "1"
    await sandbox.stop_task("s1", "2")
    assert await sandbox.start_task("s1", "true", str(tmp_path)) == "4"
    for task in await sandbox.tasks("s1"):
        await sandbox.stop_task("s1", task.id)


async def test_only_the_last_tasks_that_ended_are_kept(tmp_path):
    sandbox = await box(tmp_path)
    root = Path(str(sandbox.layout.tasks)) / "s1"
    await sandbox.start_task("s1", "sleep 30", str(tmp_path))
    for number in range(2, 14):
        await sandbox.start_task("s1", "true", str(tmp_path))
        await ended(root / str(number))
    # The one still running stays, however old; of the rest, the last ten at each launch.
    kept = [task.id for task in await sandbox.tasks("s1")]
    assert kept == ["1", *(str(number) for number in range(3, 14))]
    await sandbox.stop_task("s1", "1")


async def test_a_long_output_keeps_its_beginning_and_its_end(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_output_chars", 1000)
    sandbox = await box(tmp_path)
    await sandbox.start_task("s1", "seq 1 2000; sleep 0.8; echo last", str(tmp_path))
    await sandbox.start_task("s1", "seq 1 200", str(tmp_path))
    folder = Path(str(sandbox.layout.tasks)) / "s1"
    # While it runs, the last lines are already there.
    await asyncio.sleep(0.4)
    (running,) = await sandbox.tasks("s1", "1", lines=1)
    assert (running.state, running.output) == ("running", "2000")
    assert await ended(folder / "1") == {"reason": "done", "code": 0}
    text = (folder / "1" / "output").read_text()
    left = len("".join(f"{n}\n" for n in range(1, 2001)) + "last\n") - 1000
    assert text.startswith("1\n2\n3\n") and text.endswith("1999\n2000\nlast\n")
    assert f"[output cut to make room: {left} characters left out here]" in text
    assert len(text) < 1100
    # One that fits is kept whole.
    await ended(folder / "2")
    assert (folder / "2" / "output").read_text() == "".join(f"{n}\n" for n in range(1, 201))


async def test_the_first_command_of_a_session_may_be_a_task(tmp_path):
    sandbox = await box(tmp_path)
    # The session's folder is not there yet: it is made, and the task starts in it.
    workspace = sandbox.session_paths("s1")["workspace"]
    assert not Path(workspace).exists()
    await sandbox.start_task("s1", "pwd -P", workspace)
    folder = Path(str(sandbox.layout.tasks)) / "s1" / "1"
    assert await ended(folder) == {"reason": "done", "code": 0}
    assert (folder / "output").read_text().strip() == workspace


def test_the_script_and_the_host_name_the_same_states():
    # The script cannot import the host's enum: its own words must be the same.
    script: dict = {}
    exec(compile(SCRIPT, "script.py", "exec"), {"__name__": "script"}, script)
    names = [status.name for status in host.TaskStatus]
    assert {name: script[name] for name in names} == {s.name: s.value for s in host.TaskStatus}


async def test_closing_stops_the_tasks_of_every_session(tmp_path, monkeypatch):
    sandbox = await box(tmp_path)
    calls: list[str] = []
    run = sandbox._run

    async def counted(op, data=None, **request):
        calls.append(op)
        return await run(op, data, **request)

    monkeypatch.setattr(sandbox, "_run", counted)
    # 1. None was started from here: the sandbox is not asked.
    await sandbox.stop_tasks()
    assert calls == []
    # 2. The ones that run are stopped in every session; one that ended stays as it ended.
    marker = tmp_path / "late"
    await sandbox.start_task("s1", f"(sleep 1; touch {marker}) & sleep 30", str(tmp_path))
    await sandbox.start_task("s1", "exit 5", str(tmp_path))
    await sandbox.start_task("s2", "sleep 30", str(tmp_path))
    await ended(Path(str(sandbox.layout.tasks)) / "s1" / "2")
    await sandbox.stop_tasks()
    first, second = await sandbox.tasks("s1")
    assert (first.state, second.state, second.code) == ("stopped", "done", 5)
    assert (await sandbox.tasks("s2"))[0].state == "stopped"
    await asyncio.sleep(1.2)
    assert not marker.exists()
    # 3. Nothing is left to stop: a second time does not ask again.
    calls.clear()
    await sandbox.stop_tasks()
    assert calls == []


def waited(sandbox, command, cwd, **more):
    """A command the harness waits for, with what the bash tool would pass."""
    given = {"wait": 30, "token": "tok1", "chars": 1000, "log": str(cwd / "full.log"), **more}
    return sandbox.run_task("s1", command, str(cwd), **given)


def folders(sandbox) -> list[str]:
    root = Path(str(sandbox.layout.tasks)) / "s1"
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []


async def test_a_command_that_is_waited_for_leaves_nothing_behind(tmp_path):
    sandbox = await box(tmp_path)
    ran = await waited(sandbox, "mkdir -p sub && cd sub && echo hi; echo err >&2; exit 3", tmp_path)
    assert (ran.state, ran.code, ran.output, ran.timed_out, ran.log) == ("done", 3, "hi\nerr\n", False, None)
    # It says where it ended, and its folder is gone.
    assert ran.cwd == str((tmp_path / "sub").resolve()) and folders(sandbox) == []
    assert await sandbox.tasks("s1") == []


async def test_a_command_out_of_time_is_stopped_with_what_it_printed(tmp_path):
    sandbox = await box(tmp_path)
    marker = tmp_path / "late"
    ran = await waited(sandbox, f"echo begin; (sleep 1; touch {marker}) & sleep 30", tmp_path, wait=0.5)
    assert (ran.state, ran.code, ran.output, ran.timed_out) == ("stopped", None, "begin\n", True)
    assert folders(sandbox) == []
    await asyncio.sleep(1.2)
    assert not marker.exists()


async def test_where_a_pause_keeps_the_processes_a_waited_command_has_no_cap_either(tmp_path):
    class Sleeping(LocalSandbox):
        freeze = True  # stands for E2B: only the flag is looked at

    sandbox = Sleeping(root=str(tmp_path)).bind("user-1")
    await sandbox.prepare()
    # 1. While it is waited for, its folder says no cap: sent to the background it would go on.
    running = asyncio.ensure_future(waited(sandbox, "sleep 1; echo done", tmp_path))
    root = Path(str(sandbox.layout.tasks)) / "s1"
    for _ in range(100):
        found = [path for path in root.glob("*/seconds")] if root.exists() else []
        if found:
            break
        await asyncio.sleep(0.05)
    assert json.loads(found[0].read_text()) == 0
    assert (await running).output == "done\n"
    # 2. One that is not sent there still stops when its wait ends.
    ran = await waited(sandbox, "sleep 30", tmp_path, wait=0.5)
    assert (ran.state, ran.timed_out) == ("stopped", True) and folders(sandbox) == []


async def test_a_long_output_of_a_waited_command_goes_whole_to_a_file(tmp_path):
    sandbox = await box(tmp_path)
    ran = await waited(sandbox, "seq 1 2000", tmp_path)
    whole = "".join(f"{n}\n" for n in range(1, 2001))
    assert ran.output.startswith("1\n2\n") and ran.output.endswith("1999\n2000\n")
    assert f"[... {len(whole) - 1000} bytes cut; the full output is in {ran.log} ...]" in ran.output
    assert Path(ran.log).read_text() == whole and folders(sandbox) == []


async def test_a_waited_command_is_not_one_of_the_sessions_tasks(tmp_path):
    sandbox = await box(tmp_path)
    for _ in range(setting.harness_task_max):
        await sandbox.start_task("s1", "sleep 30", str(tmp_path))
    # It runs with the three places taken, and takes no number.
    assert (await waited(sandbox, "echo free", tmp_path)).output == "free\n"
    assert folders(sandbox) == ["1", "2", "3"]
    await sandbox.stop_tasks()
    assert await sandbox.start_task("s1", "true", str(tmp_path)) == "4"


async def test_dropping_a_command_waits_for_its_watcher_to_leave(tmp_path, monkeypatch):
    sandbox = await box(tmp_path)
    # A shorter limit for the tools does not cut the wait.
    monkeypatch.setattr(setting, "tool_timeout_seconds", 0.2)
    folder = Path(str(sandbox.layout.tasks)) / "s1" / "waited-tok1"
    folder.mkdir(parents=True)
    # A watcher that takes half a second to leave, of a command that already ended.
    watcher = await asyncio.create_subprocess_exec("sleep", "0.5")
    (folder / "watcher").write_text(str(watcher.pid))
    (folder / "exit").write_text('{"reason": "done", "code": 0}')
    await sandbox.drop_task("s1", "tok1")
    with pytest.raises(ProcessLookupError):
        os.kill(watcher.pid, 0)
    assert folders(sandbox) == []


async def test_a_command_nobody_waits_for_any_more_is_kept_or_dropped(tmp_path):
    sandbox = await box(tmp_path)
    # 1. Kept: it goes on as the next task, and ends by itself with its code.
    waiting = asyncio.create_task(waited(sandbox, "echo one; sleep 1; echo two; exit 7", tmp_path))
    await asyncio.sleep(0.4)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert folders(sandbox) == ["waited-tok1"] and await sandbox.tasks("s1") == []
    assert await sandbox.keep_task("s1", "tok1") == "1"
    assert (await sandbox.tasks("s1"))[0].state == "running"
    assert await ended(Path(str(sandbox.layout.tasks)) / "s1" / "1") == {"reason": "done", "code": 7}
    assert (await sandbox.tasks("s1", "1"))[0].output == "one\ntwo"
    # 2. Dropped: stopped with all it started, and nothing left of it.
    marker = tmp_path / "late"
    waiting = asyncio.create_task(waited(sandbox, f"(sleep 1; touch {marker}) & sleep 30", tmp_path, token="tok2"))
    await asyncio.sleep(0.4)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    await sandbox.drop_task("s1", "tok2")
    assert folders(sandbox) == ["1"]
    await asyncio.sleep(1.2)
    assert not marker.exists()
    # A token nobody waits with is an error to keep, and nothing to drop.
    with pytest.raises(SandboxError, match="no command is waited for"):
        await sandbox.keep_task("s1", "nobody")
    await sandbox.drop_task("s1", "nobody")


async def test_what_a_harness_that_died_waiting_left_is_removed_and_closing_stops_it(tmp_path):
    sandbox = await box(tmp_path)
    waiting = asyncio.create_task(waited(sandbox, "sleep 30", tmp_path))
    await asyncio.sleep(0.4)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    # Closing stops it too, though it has no number.
    await sandbox.stop_tasks()
    left = Path(str(sandbox.layout.tasks)) / "s1" / "waited-tok1"
    assert json.loads((left / "exit").read_text())["reason"] == "stopped"
    # The next command of the session removes what was left.
    await waited(sandbox, "true", tmp_path, token="tok2")
    assert folders(sandbox) == []


async def test_a_waited_command_starts_in_the_sessions_folder_when_its_own_is_gone(tmp_path):
    sandbox = await box(tmp_path)
    ran = await waited(sandbox, "pwd -P", tmp_path / "gone")
    assert ran.output.strip() == sandbox.session_paths("s1")["workspace"]
    # The folder that was gone is not made again.
    assert not (tmp_path / "gone").exists()


async def test_what_is_asked_for_after_a_waited_command_runs_also_when_it_is_stopped(tmp_path):
    sandbox = await box(tmp_path)
    ran = await waited(sandbox, "echo one > f.txt", tmp_path, after="cat f.txt")
    assert ran.after == "one\n"
    late = await waited(sandbox, "echo two > f.txt; sleep 30", tmp_path, wait=1, after="cat f.txt")
    assert late.timed_out and late.after == "two\n"


async def test_where_a_pause_keeps_the_processes_a_task_has_no_cap_and_is_not_lost(tmp_path, monkeypatch):
    class Sleeping(LocalSandbox):
        freeze = True  # stands for E2B: only the flag is looked at

    monkeypatch.setattr(setting, "harness_task_seconds", 0.4)
    sandbox = Sleeping(root=str(tmp_path)).bind("user-1")
    await sandbox.prepare()
    await sandbox.start_task("s1", "sleep 30", str(tmp_path))
    folder = Path(str(sandbox.layout.tasks)) / "s1" / "1"
    # 1. Past the time that would have ended it: it still runs.
    await asyncio.sleep(1.2)
    (task,) = await sandbox.tasks("s1")
    assert task.state == "running" and json.loads((folder / "seconds").read_text()) == 0
    # 2. The sandbox slept an hour, by the clock on the wall: it still runs, it is not lost.
    (folder / "started").write_text(json.dumps(time.time() - 3600))
    (task,) = await sandbox.tasks("s1")
    assert task.state == "running"
    # 3. Its watcher dies: now it is lost, as anywhere.
    os.kill(json.loads((folder / "watcher").read_text()), signal.SIGKILL)
    os.kill(json.loads((folder / "pid").read_text()), signal.SIGKILL)
    await asyncio.sleep(0.3)
    (task,) = await sandbox.tasks("s1")
    assert task.state == "lost"
