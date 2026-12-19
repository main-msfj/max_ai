"""The machine where the agent works: one per user.

``.agent/`` lives inside it (see Layout): skills and the user's files go
in, and commands run there.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import logging
import os
import posixpath
import shlex
import typing as t
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel

from ..config import setting
from ..errors.sandbox import SandboxError
from .component import ComponentBase
from .layout import SCRIPT, Layout
from .session_store import validate_id

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CommandResult:
    """What a command printed and how it ended."""

    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool = False


class TaskStatus(str, Enum):
    """How a background task is."""

    RUNNING = "running"
    DONE = "done"  # it ended by itself
    CAP = "cap"  # ended at the time limit
    STOPPED = "stopped"  # someone stopped it
    LOST = "lost"  # not running, and it never said how it ended


@dataclass(frozen=True)
class TaskState:
    """What is known of a background task."""

    id: str
    command: str
    started: float  # when it was launched, seconds since 1970
    state: TaskStatus
    code: int | None  # its exit code, when it ended by itself
    output: str  # the last lines it printed


@dataclass(frozen=True)
class TaskRun:
    """How a command the harness waited for ended."""

    state: TaskStatus
    code: int | None  # its exit code, when it ended by itself
    output: str  # what it printed; a long one keeps its beginning and its end
    cwd: str | None  # the folder it ended in; None when it was killed
    timed_out: bool  # its time passed and it was stopped
    log: str | None  # the file with the whole output, when ``output`` was cut
    after: str  # what the command given as ``after`` printed


class SandboxCore(ComponentBase[BaseModel], ABC):
    """Implement once per provider: Local, Docker, ACA, Firecracker.

    A child only says where ``.agent/`` goes (``base``) and how a command
    runs; it also defines its config model and ``_to_config`` /
    ``_from_config``. Everything else is written here, once.
    """

    # What only the harness does: these read or write setting.json, or write the skills.
    HARNESS_OPS: t.ClassVar[frozenset[str]] = frozenset({
        "create", "install", "settings",
    })
    isolated: t.ClassVar[bool] = False  # True when a command cannot reach the host's own files
    TASK_LIST_SECONDS: t.ClassVar[float] = 20  # a look is short: it must not keep a sandbox on
    WORKSPACE_FILES_MAX: t.ClassVar[int] = 500  # paths kept of a session's files; the rest are left out
    freeze: bool = False  # True: a task past its time sleeps with the sandbox and goes on when it wakes
    DOWNLOAD_BYTES: t.ClassVar[int] = 20 * 1024 * 1024  # largest file download_file brings
    WAIT_MARGIN: t.ClassVar[float] = 15  # seconds a waited command's call outlives its wait
    WAITED_OUTPUT_CHARS: t.ClassVar[int] = 10_000_000  # output kept of a waited command

    component_type = "sandbox"

    def __init__(self, base: str, extra_env: list[str] | None = None) -> None:
        self.layout = Layout(base)
        # Names of variables of this machine that the commands also see.
        self.extra_env = list(extra_env or [])
        # Set by bind(): whose machine this is and what its commands see.
        self.identifier: str | None = None
        self.variables: dict[str, str] = {}
        self._started_tasks = False  # a background task was started from here

    # -------- EACH PROVIDER ------------------------------------------------------
    @abstractmethod
    async def execute_command(
        self,
        command: str,
        *,
        timeout: float = 60,
        stdin: bytes | None = None,
        harness: bool = False,
    ) -> CommandResult:
        """Run ``command`` with bash in the sandbox, with ``self.environment()``
        in its environment. A failing command is an exit code; only
        infrastructure problems raise. ``harness``: it is the harness's own
        work (it writes the settings or a skill), never a command of the model."""

    async def close(self) -> None:
        """Release what the provider started (a container). Nothing by default."""

    async def keep(self, seconds: float) -> None:
        """Stay on ``seconds`` more without a command, then close by itself. Nothing by default."""

    # -------- WRITTEN ONCE -------------------------------------------------------
    def bind(self, identifier: str, variables: dict[str, str] | None = None) -> t.Self:
        """A copy for one user: ``identifier`` names whose machine it is,
        ``variables`` is what their commands see. ``self`` is never changed
        and the variables are never serialized."""
        bound = copy.copy(self)
        bound.identifier = identifier
        bound.variables = dict(variables or {})
        return bound

    def environment(self) -> dict[str, str]:
        """What the commands see besides the provider's own: the variables
        named in ``extra_env`` that this machine has, read now and never
        stored, and the user's ``variables``."""
        extra = {name: os.environ[name] for name in self.extra_env if name in os.environ}
        return {**extra, **self.variables}

    async def prepare(self) -> None:
        """Create ``.agent/`` if it is missing; never overwrite what is there."""
        await self._run("create", **self.layout.skeleton())

    def session_paths(self, session_id: str) -> dict[str, str]:
        """Where a session works in the sandbox: what the prompt shows."""
        validate_id("session_id", session_id)
        return {
            "workspace": str(self.layout.workspace / session_id),
            "tmp": str(self.layout.tmp / session_id),
        }

    async def workspace_files(self, session_id: str) -> list[str]:
        """The files of the session's folder, as paths inside it, sorted and
        at most ``WORKSPACE_FILES_MAX``. Listed as the user, like any command."""
        answer = await self._run(
            "files", timeout=self.TASK_LIST_SECONDS,
            folder=self.session_paths(session_id)["workspace"], max=self.WORKSPACE_FILES_MAX,
        )
        return answer["files"]

    async def text_files(
        self, words: list[str], cwd: str, max_bytes: int
    ) -> dict[str, tuple[str, str]] | None:
        """The words that are text files seen from ``cwd``, read as the user: for each,
        where it really is (links followed) and its content. None when together
        they are more than ``max_bytes``."""
        answer = await self._run(
            "texts", timeout=self.TASK_LIST_SECONDS, cwd=cwd, words=words, max=max_bytes,
        )
        if answer["over"]:
            return None
        return {word: (path, text) for word, (path, text) in answer["files"].items()}

    async def upload_file(
        self, session_id: str, path: str, content: bytes, *, temporary: bool = False
    ) -> str:
        """Put a file the user attached (an image, a PDF) at ``path`` inside
        the session's folder; with ``temporary``, inside the session's tmp
        folder instead. Returns where it is in the sandbox."""
        validate_id("session_id", session_id)
        if posixpath.isabs(path):
            raise ValueError(f"{path} must be relative to the session's folder")
        root = self.layout.tmp if temporary else self.layout.workspace
        answer = await self._run(
            "upload", content, folder=str(root / session_id), path=path,
        )
        return answer["path"]

    async def download_file(self, session_id: str, path: str) -> bytes:
        """The content of a file of the session: ``path`` is inside its
        workspace, or the whole path of one in its workspace or its tmp."""
        paths = self.session_paths(session_id)
        # What a tool returned is in tmp; anything else must be in the workspace.
        temporary = path.startswith(paths["tmp"] + "/")
        answer = await self._run(
            "download", folder=paths["tmp" if temporary else "workspace"],
            path=path, max=self.DOWNLOAD_BYTES,
        )
        return base64.b64decode(answer["data"])

    async def start_task(self, session_id: str, command: str, cwd: str) -> str:
        """Start ``command`` as a background task of the session and return
        its id. It runs inside the sandbox for at most ``harness_task_seconds``,
        whatever happens to this process; without a cap where a pause keeps the
        processes: there it sleeps with the sandbox and goes on."""
        validate_id("session_id", session_id)
        answer = await self._run(
            "task_start", folder=str(self.layout.tasks / session_id),
            command=command, cwd=cwd, home=self.session_paths(session_id)["workspace"],
            seconds=0 if self.freeze else setting.harness_task_seconds,
            max=setting.harness_task_max, limit=setting.harness_task_output_chars,
        )
        self._started_tasks = True
        return answer["id"]

    async def tasks(
        self, session_id: str, task_id: str | None = None, lines: int = 20
    ) -> list[TaskState]:
        """The background tasks of the session, or only ``task_id``, each
        with the last ``lines`` it printed."""
        validate_id("session_id", session_id)
        answer = await self._run(
            "task_list", timeout=self.TASK_LIST_SECONDS,
            folder=str(self.layout.tasks / session_id), id=task_id, lines=lines,
        )
        return [
            TaskState(**{**task, "state": TaskStatus(task["state"])}) for task in answer["tasks"]
        ]

    async def stop_task(self, session_id: str, task_id: str) -> None:
        """Stop a background task of the session and all it started. One
        that already ended stays as it ended."""
        validate_id("session_id", session_id)
        await self._run("task_stop", folder=str(self.layout.tasks / session_id), id=task_id)

    async def run_task(
        self, session_id: str, command: str, cwd: str, *, wait: float, token: str,
        chars: int, log: str, after: str | None = None,
    ) -> TaskRun:
        """Run ``command`` and wait up to ``wait`` seconds for it: started as
        a background task is, but nothing of it is left when it ends. Whoever
        stops waiting (cancels this call) leaves it running: ``keep_task``
        makes it a task of the session, ``drop_task`` stops it. ``token``
        names it meanwhile; a longer output than ``chars`` goes whole to ``log``.
        ``after`` is a command run when it ended, also when it was stopped.
        It starts in ``cwd``, or in the session's folder when ``cwd`` is gone."""
        validate_id("session_id", session_id)
        validate_id("token", token)
        try:
            answer = await self._run(
                "task_run", timeout=wait + self.WAIT_MARGIN,
                folder=str(self.layout.tasks / session_id), command=command, cwd=cwd,
                home=self.session_paths(session_id)["workspace"],
                # The cap of a task never comes before the wait is over.
                seconds=0 if self.freeze else max(setting.harness_task_seconds, wait + self.WAIT_MARGIN),
                max=setting.harness_task_max, limit=self.WAITED_OUTPUT_CHARS,
                wait=wait, token=token, chars=chars, log=log, after=after,
            )
        except BaseException:
            # Whoever stops waiting leaves it running: closing has to ask.
            self._started_tasks = True
            raise
        return TaskRun(**{**answer, "state": TaskStatus(answer["state"])})

    async def keep_task(self, session_id: str, token: str) -> str:
        """The command ``run_task`` was waiting for with ``token`` goes on as
        a background task of the session; its id is returned."""
        validate_id("session_id", session_id)
        validate_id("token", token)
        answer = await self._run(
            "task_keep", folder=str(self.layout.tasks / session_id), token=token
        )
        return answer["id"]

    async def drop_task(self, session_id: str, token: str) -> None:
        """Stop the command ``run_task`` was waiting for with ``token`` and
        remove what it left."""
        validate_id("session_id", session_id)
        validate_id("token", token)
        # It waits for the watcher to leave: a short limit for the tools must not cut it.
        await self._run(
            "task_drop", timeout=max(setting.tool_timeout_seconds, self.WAIT_MARGIN),
            folder=str(self.layout.tasks / session_id), token=token,
        )

    async def stop_tasks(self) -> None:
        """Stop every background task this sandbox started and that still
        runs, of every session. Called before the sandbox is closed."""
        # 1. None was started from here: the sandbox is not woken up to ask.
        if not self._started_tasks:
            return
        # 2. One call stops them all.
        await self._run("task_stop_all", folder=str(self.layout.tasks))
        self._started_tasks = False

    async def outdated_skills(self, wanted: dict[str, str]) -> list[str]:
        """The skills of ``wanted`` (name → hash or commit) that are not
        installed, whose key in ``setting.json`` is another one, or whose
        files are no longer the ones that were installed."""
        if not wanted:
            return []
        # 1. What the settings say, and what is really on disk.
        installed = await self.installed_skills()
        answer = await self._run("hashes", folder=str(self.layout.skills), names=list(wanted))
        on_disk: dict[str, str | None] = answer["hashes"]
        outdated: list[str] = []
        for name, key in wanted.items():
            known = installed.get(name, {})
            # 2. Another version, or never installed.
            if known.get("key") != key:
                outdated.append(name)
            # 3. The same version, but someone changed its files in the sandbox.
            elif known.get("hash") != on_disk.get(name):
                logger.warning(
                    "The skill %s was changed inside the sandbox of %s; it is installed again.",
                    name, self.identifier,
                )
                outdated.append(name)
        return outdated

    async def installed_skills(self) -> dict[str, dict[str, str]]:
        """What ``setting.json`` says is installed: name → its ``key`` and
        ``description``."""
        answer = await self._run("settings", settings=str(self.layout.settings))
        return answer["settings"].get("skills", {})

    async def install_skill(self, name: str, key: str, archive: bytes, description: str = "") -> None:
        """Unpack ``archive`` (a tar, compressed or not) into ``skills/<name>``,
        replacing what was there, and record ``key`` and ``description`` in
        ``setting.json``."""
        validate_id("skill name", name)
        await self._run(
            "install",
            archive,
            name=name,
            key=key,
            description=description,
            folder=str(self.layout.skills / name),
            settings=str(self.layout.settings),
            lock=str(self.layout.lock),
        )

    async def _run(
        self, op: str, data: bytes | None = None, timeout: float | None = None, **request: t.Any
    ) -> dict[str, t.Any]:
        """Run one operation of ``layout/script.py`` inside the sandbox. The
        request goes as an argument; ``data`` goes as it is on stdin, with
        its sha256 in the request so the script knows all of it arrived."""
        request["op"] = op
        if data is not None:
            request["sha256"] = hashlib.sha256(data).hexdigest()
        result = await self.execute_command(
            f"python3 -c {shlex.quote(SCRIPT)} {shlex.quote(json.dumps(request))}",
            timeout=timeout or setting.tool_timeout_seconds,
            stdin=data,
            harness=op in self.HARNESS_OPS,
        )
        if result.timed_out or result.exit_code != 0:
            raise SandboxError(f"{op} failed in the sandbox: {result.stderr.strip() or 'timed out'}")
        answer = json.loads(result.stdout)
        if not answer.pop("ok"):
            raise SandboxError(f"{op} failed in the sandbox: {answer['error']}")
        return answer
