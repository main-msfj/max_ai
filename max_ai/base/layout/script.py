"""Everything the harness does to ``.agent/`` from outside, run inside the
environment: create it, read its settings, put a file in, install a skill.

Standard library only. The request is one JSON argument (``op`` says what
to do); a file or a skill arrives as raw bytes on stdin; the answer is one
JSON on stdout.

Nothing is ever left half done: every file and folder is built under a
temporary name and renamed into place, and what arrives is checked against
its sha256 first, so a connection cut in the middle changes nothing.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import hashlib
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import typing as t

# A request and its answer: what JSON carries.
Json = t.Dict[str, t.Any]

# Temporary names start like this; what a killed run left behind is removed
# by a later install, once it is old enough.
INCOMING = ".incoming-"
STALE_SECONDS = 3600
# The states of a task; the same words as TaskStatus on the host.
RUNNING, DONE, CAP, STOPPED, LOST = "running", "done", "cap", "stopped", "lost"
# A task with no end written still counts as running this long after its cap.
GRACE_SECONDS = 5
# How much of the end of an output is read to show its last lines.
TAIL_BYTES = 1 << 16
# How many tasks that ended a session keeps; older ones are removed.
KEPT_TASKS = 10
# How often a watcher looks whether its command ended without printing.
POLL_SECONDS = 0.2
# How often a command the harness waits for is looked at.
WAIT_SECONDS = 0.02
# The folder of a command the harness waits for: this, then the harness's token.
WAITED = "waited-"
# Seconds for what runs when a waited command ended.
AFTER_SECONDS = 5
# The shell of a task: it runs the command and, as it leaves, writes where it
# was into the file its first argument numbers.
SHELL = 'trap "pwd -P >&$0" EXIT; eval "$1"'
# What takes the place of the middle of an output too long to keep.
CUT = "\n[output cut to make room: {left} characters left out here]\n"


def inside(folder: str, path: str) -> str:
    """``path`` under ``folder`` with symlinks followed, or an error. ``folder``
    itself is never a link: it would lead to another session's."""
    if os.path.islink(folder):
        raise ValueError(f"{folder} is a link")
    folder = os.path.realpath(folder)
    full = os.path.realpath(os.path.join(folder, path))
    if not full.startswith(folder + os.sep):
        raise ValueError(f"{path} leaves {folder}")
    return full


def receive(folder: str, sha256: str) -> str:
    """Stdin saved under a temporary name in ``folder``, only if all of it
    arrived. The caller renames it into place."""
    handle, temp = tempfile.mkstemp(dir=folder, prefix=INCOMING)
    digest = hashlib.sha256()
    with os.fdopen(handle, "wb") as file:
        while True:
            chunk = sys.stdin.buffer.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            file.write(chunk)
        file.flush()
        os.fsync(file.fileno())
    if digest.hexdigest() != sha256:
        os.unlink(temp)
        raise ValueError("the content arrived incomplete; nothing was changed")
    return temp


def write_settings(path: str, content: Json) -> None:
    """Replace ``setting.json`` in one step: a reader sees the old one or
    the new one, never half."""
    handle, temp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=INCOMING)
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        file.write(json.dumps(content, indent=2) + "\n")
        file.flush()
        os.fsync(file.fileno())
    os.chmod(temp, 0o600)
    os.replace(temp, path)


def read_settings(path: str) -> Json:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


@contextlib.contextmanager
def locked(path: str) -> t.Generator[None, None, None]:
    """One install at a time in this ``.agent/``. The system frees the lock
    when the process ends, also when it is killed."""
    with open(path, "a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def create(request: Json) -> Json:
    for folder in request["folders"]:
        os.makedirs(folder, exist_ok=True)
    # Where the harness is another user: the agent's one writes only here.
    for folder in request.get("open", []):
        os.chmod(folder, 0o777)
    settings = request["settings"]
    handle, temp = tempfile.mkstemp(dir=os.path.dirname(settings), prefix=INCOMING)
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        file.write(json.dumps(request["content"], indent=2) + "\n")
    os.chmod(temp, 0o600)
    # link fails if the file exists and never shows it empty: two creations
    # at once leave one complete setting.json, and an existing one stays.
    try:
        os.link(temp, settings)
    except FileExistsError:
        pass
    os.unlink(temp)
    return {}


def settings(request: Json) -> Json:
    return {"settings": read_settings(request["settings"])}


def upload(request: Json) -> Json:
    full = inside(request["folder"], request["path"])
    os.makedirs(os.path.dirname(full), exist_ok=True)
    temp = receive(os.path.dirname(full), request["sha256"])
    os.chmod(temp, 0o644)
    os.replace(temp, full)
    sweep(os.path.dirname(full))
    return {"path": full}


def download(request: Json) -> Json:
    """One file of ``folder``, whole, as base64: JSON carries no bytes."""
    full = inside(request["folder"], request["path"])
    # 1. Only a plain file: a pipe would never end.
    if not os.path.isfile(full):
        raise ValueError(f"{request['path']} is not a file")
    # 2. One byte more than allowed is enough to know it is too large.
    with open(full, "rb") as file:
        data = file.read(request["max"] + 1)
    if len(data) > request["max"]:
        raise ValueError(f"{request['path']} is larger than {request['max']} bytes")
    return {"data": base64.b64encode(data).decode()}


def unpack(packed: str, folder: str) -> None:
    """Only plain files and folders: no links, nothing outside ``folder``."""
    with tarfile.open(packed) as archive:
        for member in archive:
            if member.isdir():
                os.makedirs(inside(folder, member.name), exist_ok=True)
            elif member.isfile():
                full = inside(folder, member.name)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "wb") as file:
                    # A plain file always has its content in the archive.
                    shutil.copyfileobj(t.cast("t.IO[bytes]", archive.extractfile(member)), file)
                os.chmod(full, 0o755 if member.mode & 0o100 else 0o644)


def digest(folder: str) -> str | None:
    """One hash of everything in ``folder``: each file's path, whether it
    runs, and its content. None when the folder is not there."""
    if not os.path.isdir(folder):
        return None
    total = hashlib.sha256()
    for root, folders, files in os.walk(folder):
        folders.sort()
        for name in sorted(files + [f for f in folders if os.path.islink(os.path.join(root, f))]):
            full = os.path.join(root, name)
            total.update(os.path.relpath(full, folder).encode() + b"\0")
            # A link counts as where it points, never as what is there.
            if os.path.islink(full):
                total.update(b"link\0" + os.readlink(full).encode() + b"\0")
                continue
            total.update(b"x\0" if os.lstat(full).st_mode & 0o100 else b"-\0")
            with open(full, "rb") as file:
                for chunk in iter(lambda: file.read(1 << 20), b""):
                    total.update(chunk)
            total.update(b"\0")
    return total.hexdigest()


def hashes(request: Json) -> Json:
    """The hash of each skill folder asked for, as it is on disk now."""
    folder: str = request["folder"]
    names: list[str] = request["names"]
    return {"hashes": {name: digest(os.path.join(folder, name)) for name in names}}


def install(request: Json) -> Json:
    name, key, target = request["name"], request["key"], request["folder"]
    parent = os.path.dirname(target)
    # Receive everything BEFORE taking the lock: a slow connection never
    # keeps the others waiting, and a cut one stops here, nothing touched.
    packed = receive(parent, request["sha256"])
    try:
        with locked(request["lock"]):
            sweep(parent)
            sweep(os.path.dirname(request["settings"]))
            current = read_settings(request["settings"])
            skills = current.setdefault("skills", {})
            # Someone installed it while this call waited for the lock, and
            # what is on disk is still what was installed.
            known: Json = skills.get(name) or {}
            found = digest(target)
            if known.get("key") == key and found is not None and known.get("hash") == found:
                return {"installed": False}

            fresh = tempfile.mkdtemp(dir=parent, prefix=INCOMING)
            try:
                unpack(packed, fresh)
            except BaseException:
                shutil.rmtree(fresh, ignore_errors=True)
                raise
            os.chmod(fresh, 0o755)

            # 1. Forget the old key first. If anything stops between here and
            #    step 3, the settings say "not installed" and the next run
            #    installs again: they never name a version that is not there.
            if skills.pop(name, None) is not None:
                write_settings(request["settings"], current)
            # 2. Swap the folders: two renames, the old one deleted after.
            old = fresh + ".old"
            if os.path.lexists(target):
                os.replace(target, old)
            os.replace(fresh, target)
            shutil.rmtree(old, ignore_errors=True)
            # 3. Record the new key, what the prompt says of the skill, and the
            #    hash of its files: a later change to them is noticed.
            skills[name] = {
                "key": key,
                "description": request.get("description", ""),
                "hash": digest(target),
            }
            write_settings(request["settings"], current)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(packed)
    return {"installed": True}


def sweep(folder: str) -> None:
    """Remove what a killed install left behind long ago. Recent temporary
    names may belong to an install still receiving its content."""
    for entry in os.listdir(folder):
        if not entry.startswith(INCOMING):
            continue
        leftover = os.path.join(folder, entry)
        # Another install may remove its own temporary file meanwhile.
        with contextlib.suppress(OSError):
            if time.time() - os.lstat(leftover).st_mtime > STALE_SECONDS:
                shutil.rmtree(leftover) if os.path.isdir(leftover) else os.unlink(leftover)


def put(folder: str, name: str, value: t.Any, once: bool = False) -> None:
    """Write one small file of a task whole. With ``once`` the first to
    write it wins, and a later one changes nothing."""
    handle, temp = tempfile.mkstemp(dir=folder, prefix=INCOMING)
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        file.write(json.dumps(value))
    os.chmod(temp, 0o644)
    target = os.path.join(folder, name)
    if not once:
        os.replace(temp, target)
        return
    # link fails if the file exists: nobody writes over an end already told.
    with contextlib.suppress(FileExistsError):
        os.link(temp, target)
    os.unlink(temp)


def get(folder: str, name: str) -> t.Any:
    """One small file of a task, or None when it is not there."""
    try:
        with open(os.path.join(folder, name), encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return None


def get_text(folder: str, name: str) -> str | None:
    """One file of a task that is plain text, or None when it has nothing."""
    try:
        with open(os.path.join(folder, name), encoding="utf-8") as file:
            return file.read().strip() or None
    except FileNotFoundError:
        return None


def alive(pid: t.Any) -> bool:
    """Whether a process with this number exists."""
    if not isinstance(pid, int):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def tail(path: str, lines: int) -> str:
    """The last ``lines`` lines of a file, reading only its end."""
    if lines <= 0 or not os.path.isfile(path):
        return ""
    with open(path, "rb") as file:
        file.seek(0, os.SEEK_END)
        file.seek(max(0, file.tell() - TAIL_BYTES))
        text = file.read().decode("utf-8", "replace")
    return "\n".join(text.splitlines()[-lines:])


def task_folder(root: str, name: str) -> str:
    """The folder of one task of a session, or an error when there is none."""
    folder = inside(root, name)
    if not name.isdigit() or not os.path.isdir(folder):
        raise ValueError(f"there is no task {name}")
    return folder


class Output:
    """What a task prints, on disk: all of it while it fits in ``limit``,
    then only its beginning and its end."""

    def __init__(self, file: t.IO[bytes], limit: int) -> None:
        self.file = file
        self.half = limit // 2
        self.total = 0  # everything printed so far
        self.end = b""  # the last half, once the first one is written

    def add(self, chunk: bytes) -> None:
        # 1. The first half is written as it comes; of the rest, only the end.
        first = chunk[: max(0, self.half - self.total)]
        self.file.write(first)
        self.end = (self.end + chunk[len(first) :])[-self.half :]
        self.total += len(chunk)
        # 2. The end is written again behind the first half, with what was left out.
        if self.total > self.half:
            left = self.total - 2 * self.half
            self.file.seek(self.half)
            self.file.truncate()
            self.file.write((CUT.format(left=left).encode() if left > 0 else b"") + self.end)
        self.file.flush()


def watch(folder: str, command: str, cwd: str, seconds: float, limit: int) -> None:
    """Stays beside one background task: runs it, keeps what it prints, ends
    it at the cap and writes how it ended. Without a cap (0) only its own end ends it."""
    deadline = time.monotonic() + seconds if seconds else float("inf")
    # It works from inside the folder: the folder may get another name meanwhile.
    os.chdir(folder)
    folder = "."
    with open("output", "wb") as file, open("cwd", "wb") as where:
        # 1. The command in its own group: killing the group kills all it started.
        process = subprocess.Popen(
            ["bash", "-c", SHELL, str(where.fileno()), command],
            pass_fds=(where.fileno(),),
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        with contextlib.suppress(OSError):
            put(folder, "pid", process.pid)
        # A stop that came before the pid was written, or whose folder is gone already.
        if get(folder, "exit") is not None or get(folder, "pid") is None:
            os.killpg(process.pid, signal.SIGKILL)
        # 2. What it prints is kept until it ends by itself, or the cap ends it.
        output, pipe = Output(file, limit), t.cast("t.IO[bytes]", process.stdout).fileno()
        code, reason = None, CAP
        while time.monotonic() < deadline:
            over = process.poll() is not None
            ready = select.select([pipe], [], [], 0 if over else POLL_SECONDS)[0]
            chunk = os.read(pipe, 1 << 16) if ready else b""
            if chunk:
                output.add(chunk)
            elif ready or over:
                # Nothing more will come: it ended, or it closed its output.
                with contextlib.suppress(subprocess.TimeoutExpired):
                    code = process.wait(max(0.0, deadline - time.monotonic()) if seconds else None)
                    reason = DONE
                break
        if reason == CAP:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    # 3. How it ended.
    put(folder, "exit", {"reason": reason, "code": code}, once=True)


def numbered(root: str) -> list[str]:
    """The tasks of a session, in the order they started."""
    if not os.path.isdir(root):
        return []
    return sorted((name for name in os.listdir(root) if name.isdigit()), key=int)


def launch(request: Json, waited: str | None = None) -> str:
    """Start one task and return its folder. ``waited``: the harness waits
    for it, so it has no number and is not one of the session's tasks."""
    root: str = request["folder"]
    os.makedirs(root, exist_ok=True)
    # Where it starts: the folder asked for, or the session's when that one is gone.
    start: str = request["cwd"]
    if not os.path.isdir(start):
        start = request["home"]
        os.makedirs(start, exist_ok=True)
    with locked(os.path.join(root, ".lock")):
        sweep(root)
        states = [task_state(os.path.join(root, name), 0) for name in numbered(root)]
        # 1. No more than the session may have running at once; one waited for is free.
        if waited is None and sum(task["state"] == RUNNING for task in states) >= request["max"]:
            raise ValueError(
                f"this session already has {request['max']} background tasks running; "
                "wait for one to end or stop one"
            )
        # 2. Of the ones that ended, only the last ones are kept; and what a
        #    harness that died while it waited left behind goes.
        ended = [task["id"] for task in states if task["state"] != RUNNING]
        for name in ended[:-KEPT_TASKS]:
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
        for name in os.listdir(root):
            left = os.path.join(root, name)
            if name.startswith(WAITED) and task_state(left, 0)["state"] != RUNNING:
                shutil.rmtree(left, ignore_errors=True)
        # 3. The folder of the task, whole from the start: the next number, or its token.
        number = 1 + max((int(task["id"]) for task in states), default=0)
        fresh = tempfile.mkdtemp(dir=root, prefix=INCOMING)
        os.chmod(fresh, 0o755)
        put(fresh, "command", request["command"])
        put(fresh, "started", time.time())
        put(fresh, "seconds", request["seconds"])
        folder = inside(root, str(number) if waited is None else WAITED + waited)
        os.rename(fresh, folder)

    # 4. A copy of this process stays to watch; the call itself goes on.
    try:
        watcher = os.fork()
    except OSError:
        # No watcher: the task never ran, and must not count as running.
        shutil.rmtree(folder, ignore_errors=True)
        raise
    if watcher == 0:
        try:
            os.setsid()
            # Nothing of the call stays open, or whoever called would wait for it.
            null = os.open(os.devnull, os.O_RDWR)
            for stream in (0, 1, 2):
                os.dup2(null, stream)
            watch(folder, request["command"], start, request["seconds"], request["limit"])
        finally:
            os._exit(0)
    put(folder, "watcher", watcher)
    return folder


def task_start(request: Json) -> Json:
    return {"id": os.path.basename(launch(request))}


def task_run(request: Json) -> Json:
    """Start a command and wait for it: how it ended, what it printed and
    where it was. Nothing of it is left when this answers."""
    # 1. Start it, with the token of who waits.
    folder = launch(request, waited=request["token"])
    watcher: int = get(folder, "watcher")
    # 2. Wait until it says how it ended, or its time passes.
    deadline = time.monotonic() + request["wait"]
    while get(folder, "exit") is None and time.monotonic() < deadline:
        time.sleep(WAIT_SECONDS)
    # 3. Out of time: stop it, and say so.
    timed_out = get(folder, "exit") is None
    if timed_out:
        stop(folder)
    # The watcher closes the output before it leaves.
    for _ in range(100):
        if os.waitpid(watcher, os.WNOHANG)[0]:
            break
        time.sleep(WAIT_SECONDS)
    # 4. What it printed: whole, or its beginning and its end with the rest in a file.
    with open(os.path.join(folder, "output"), "rb") as file:
        printed = file.read()
    log: str | None = None
    chars: int = request["chars"]
    if len(printed) > chars:
        log = str(request["log"])
        os.makedirs(os.path.dirname(log), exist_ok=True)
        shutil.move(os.path.join(folder, "output"), log)
        note = f"\n[... {len(printed) - chars} bytes cut; the full output is in {log} ...]\n"
        printed = printed[: chars // 2] + note.encode() + printed[-(chars // 2) :]
    # 5. What the caller wants run now that it ended, also when it was stopped.
    after = ""
    if request.get("after"):
        with contextlib.suppress(subprocess.SubprocessError, OSError):
            after = subprocess.run(
                ["bash", "-c", request["after"]],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=AFTER_SECONDS,
            ).stdout
    ended: dict[str, t.Any] = get(folder, "exit") or {"reason": LOST, "code": None}
    answer: dict[str, t.Any] = {
        "state": ended["reason"],
        "code": ended["code"],
        "output": printed.decode("utf-8", "replace"),
        "cwd": get_text(folder, "cwd"),
        "timed_out": timed_out,
        "log": log,
        "after": after,
    }
    # 6. Nothing is left of a command that was waited for.
    shutil.rmtree(folder, ignore_errors=True)
    return answer


def task_keep(request: Json) -> Json:
    """The harness stopped waiting for a command and the user wants it to go
    on: it becomes one more task of the session, with the next number."""
    root: str = request["folder"]
    with locked(os.path.join(root, ".lock")):
        waited = inside(root, WAITED + request["token"])
        if not os.path.isdir(waited):
            raise ValueError("no command is waited for with that token")
        number = 1 + max((int(name) for name in numbered(root)), default=0)
        os.rename(waited, os.path.join(root, str(number)))
    return {"id": str(number)}


def task_drop(request: Json) -> Json:
    """The harness stopped waiting for a command and nobody wants it: stop it
    and remove what it left."""
    waited = inside(request["folder"], WAITED + request["token"])
    # 1. Stop it, if it still runs.
    if os.path.isdir(waited):
        stop(waited)
    # 2. Its watcher still writes in the folder until it leaves: up to two seconds for it.
    for _ in range(100):
        watcher = get(waited, "watcher")
        if not os.path.isdir(waited) or (watcher is not None and not alive(watcher)):
            break
        time.sleep(WAIT_SECONDS)
    # 3. Nobody writes there any more: nothing is left of it.
    shutil.rmtree(waited, ignore_errors=True)
    return {}


def task_state(folder: str, lines: int) -> Json:
    """What is known of one task: how it ended, or whether it still runs."""
    ended = get(folder, "exit")
    if ended is None:
        # No end written: it runs while its watcher lives (or is about to be
        # written down) and its cap has not passed.
        # Without a cap it runs while its watcher lives: the sandbox may have slept meanwhile.
        seconds = get(folder, "seconds") or 0
        limit = (get(folder, "started") or 0) + seconds + GRACE_SECONDS
        watcher = get(folder, "watcher")
        running = (not seconds or time.time() < limit) and (watcher is None or alive(watcher))
        ended: dict[str, t.Any] = {"reason": RUNNING if running else LOST, "code": None}
    return {
        "id": os.path.basename(folder),
        "command": get(folder, "command"),
        "started": get(folder, "started"),
        "state": ended["reason"],
        "code": ended["code"],
        "output": tail(os.path.join(folder, "output"), lines),
    }


def task_list(request: Json) -> Json:
    """The tasks of one session, or only the one asked for."""
    root: str = request["folder"]
    wanted: str | None = request.get("id")
    # 1. The one asked for, or all of the session in the order they started.
    names = [wanted] if wanted is not None else numbered(root)
    # 2. What is known of each.
    lines: int = request["lines"]
    return {"tasks": [task_state(task_folder(root, name), lines) for name in names]}


def stop(folder: str) -> None:
    """Stop the task of ``folder`` and all it started, if it still runs."""
    if task_state(folder, 0)["state"] == RUNNING:
        # 1. Say why first: the watcher will not write over it.
        put(folder, "exit", {"reason": STOPPED, "code": None}, once=True)
        # 2. Then kill the command and all it started.
        with contextlib.suppress(ProcessLookupError, TypeError):
            os.killpg(get(folder, "pid"), signal.SIGKILL)


def task_stop(request: Json) -> Json:
    stop(task_folder(request["folder"], request["id"]))
    return {}


def task_stop_all(request: Json) -> Json:
    """Stop every task still running, of every session: the ones in the
    background and the ones a harness was waiting for."""
    root: str = request["folder"]
    sessions = sorted(os.listdir(root)) if os.path.isdir(root) else []
    for session in sessions:
        folder = os.path.join(root, session)
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            if name.isdigit() or name.startswith(WAITED):
                stop(os.path.join(folder, name))
    return {}


NOT_LISTED = (".git", "node_modules")  # folders that would fill the list of a session's files


def fail(error: OSError) -> None:
    """For ``os.walk``: a folder that cannot be read is an error, never skipped."""
    raise error


def files(request: Json) -> Json:
    """The files under ``folder``, as paths inside it, sorted and cut at
    ``max``. The folders of ``NOT_LISTED`` are not walked."""
    root: str = request["folder"]
    # 1. A session that made no file yet has no folder: nothing to list.
    #    One that cannot be looked at is an error, never an empty list.
    try:
        os.lstat(root)
    except FileNotFoundError:
        return {"files": []}
    # 2. The folder must be the session's own: one that is a link is refused.
    if os.path.islink(root):
        raise ValueError(f"{root} is a link")
    # 3. A folder that cannot be read ends the listing: never a short list.
    found: list[str] = []
    for top, folders, names in os.walk(root, onerror=fail):
        folders[:] = [name for name in folders if name not in NOT_LISTED]
        found += [os.path.relpath(os.path.join(top, name), root) for name in names]
    return {"files": sorted(found)[: request["max"]]}


def texts(request: Json) -> Json:
    """The words of ``words`` that are text files, seen from ``cwd``: where each
    one really is, links followed, and its content. ``over``: together they
    are more than ``max`` bytes."""
    found: dict[str, list[str]] = {}
    words: list[str] = request["words"]
    cwd: str = request["cwd"]
    left: int = request["max"]
    for word in words:
        full = os.path.join(cwd, os.path.expanduser(word))
        # 1. Only a plain file that can be read: a pipe would never end.
        if not os.path.isfile(full):
            continue
        try:
            with open(full, "rb") as file:
                data = file.read(left + 1)
        except OSError:
            continue
        # 2. Not text (an image, a zip): nothing the judge could read.
        if b"\0" in data[:1024]:
            continue
        # 3. One byte more than is left is enough to know it is too much.
        if len(data) > left:
            return {"files": found, "over": True}
        found[word] = [os.path.realpath(full), data.decode(errors="replace")]
        left -= len(data)
    return {"files": found, "over": False}


OPERATIONS: dict[str, t.Callable[[Json], Json]] = {
    "create": create,
    "settings": settings,
    "upload": upload,
    "download": download,
    "install": install,
    "hashes": hashes,
    "files": files,
    "texts": texts,
    "task_start": task_start,
    "task_list": task_list,
    "task_stop": task_stop,
    "task_stop_all": task_stop_all,
    "task_run": task_run,
    "task_keep": task_keep,
    "task_drop": task_drop,
}


def main() -> None:
    request = json.loads(sys.argv[1])
    try:
        answer: dict[str, t.Any] = {"ok": True, **OPERATIONS[request["op"]](request)}
    except (ValueError, OSError, tarfile.TarError) as error:
        answer = {"ok": False, "error": str(error)}
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
