"""AcaSandbox: one sandbox in Azure Container Apps per user."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import re
import shlex
import time
import typing as t
from pathlib import Path

from pydantic import BaseModel, Field

from ....base.sandbox import CommandResult, SandboxCore
from ....base.session_store import validate_id
from ....config import setting
from ....core.ids import short_id
from ....errors.sandbox import SandboxError

if t.TYPE_CHECKING:
    from azure.containerapps.sandbox import EgressPolicy
    from azure.containerapps.sandbox.aio import SandboxClient, SandboxGroupClient

logger = logging.getLogger(__name__)

HOME = "/home/agent"  # .agent/ goes here; the folder is root's
TIMED_OUT = (124, 137)  # how `timeout` ends a command it had to stop
KILL = Path(__file__).with_name("kill.sh").read_text()  # stops a cancelled command
OWNER = "max_ai"  # the label that says whose sandbox it is
IO = "/tmp/.max-ai-io"  # root's: the input and the output of each command, one folder each
STALE_MINUTES = 30  # an older folder of IO is removed by the next command
PRIVATE = "384"  # 0o600 for write_file, which reads its mode as a decimal number
EARLY = 15  # seconds before its idle limit that a sandbox is no longer trusted to be awake
WAKE = 120  # seconds a sleeping sandbox may take to run again
GONE = (404, 409)  # deleted, or not running: found or woken again, once
# exec enters as root, which is the harness. The model's commands go down to a
# user with no capability; the image names no such user, the number is enough.
AS_AGENT = "setpriv --reuid=1000 --regid=1000 --clear-groups --no-new-privs --inh-caps=-all --bounding-set=-all "


class AcaSandboxConfig(BaseModel):
    subscription_id: str
    resource_group: str
    sandbox_group: str
    region: str
    storage_account: str
    disk: str = "python-3.11"
    cpu: str = "1000m"
    memory: str = "2048Mi"
    networks: list[str] = Field(default_factory=list)
    extra_env: list[str] = Field(default_factory=list)
    freeze: bool = False
    delete_seconds: int = 300


class AcaSandbox(SandboxCore):
    """A sandbox of an Azure Container Apps sandbox group, found by its label
    ``max_ai=<identifier>``. Needs the ``azure`` extra. It enters with the
    Azure identity (``DefaultAzureCredential``), which needs the role
    "Container Apps SandboxGroup Data Owner" on the group.

    The sandbox is thrown away: it sleeps after ``harness_sandbox_idle_seconds``
    without a command (or the time ``keep()`` was given), a sleeping one wakes
    with its files and with what was running, and Azure deletes it about
    ``delete_seconds`` later. The next command creates another one.

    What must outlive it is ``.agent/workspace``: the user's own Blob
    container, named as the identifier, in ``storage_account`` (same resource
    group). The container must exist and the group's managed identity must be
    able to write it; nothing is created in the storage. A Blob keeps no
    owners or permissions and is slow with many small files, so
    ``setting.json``, the skills, tmp and the tasks stay on the sandbox's own
    disk: skills are installed again in a new sandbox, and what pip installed
    is gone with the old one.

    ``disk`` is one of Azure's public images; it needs bash, python3, setpriv
    and timeout. ``networks`` are the hosts the sandbox may reach, subdomains
    included; empty means no network at all. They are set when the sandbox is
    created: ``remove()`` it to change them.

    The model's commands run as user 1000 with no capability: they write the
    workspace, tmp and the tasks, never ``setting.json`` or the skills.

    ``freeze``: see ``E2BSandbox``; here too a sleeping sandbox keeps its
    processes. A sandbox that freezes is never deleted by Azure: ``remove()``
    it. Use it bound: ``sandbox.bind(identifier)``.
    """

    isolated = True

    component_schema = AcaSandboxConfig
    component_provider_override = "max_ai.capabilities.sandbox.aca.AcaSandbox"

    def __init__(
        self,
        subscription_id: str,
        resource_group: str,
        sandbox_group: str,
        region: str,
        storage_account: str,
        *,
        disk: str = "python-3.11",
        cpu: str = "1000m",
        memory: str = "2048Mi",
        networks: list[str] | None = None,
        extra_env: list[str] | None = None,
        freeze: bool = False,
        delete_seconds: int = 300,
    ) -> None:
        super().__init__(HOME, extra_env)
        self.subscription_id = subscription_id
        self.resource_group = resource_group
        self.sandbox_group = sandbox_group
        self.region = region
        self.storage_account = storage_account
        self.disk = disk
        self.cpu = cpu
        self.memory = memory
        self.networks = list(networks or [])
        self.freeze = freeze
        self.delete_seconds = delete_seconds  # after it fell asleep; Azure's own clock, about this long
        self._forget()

    def _forget(self) -> None:
        """Nothing is known of Azure yet: a new object, or a copy for another user."""
        self._group: SandboxGroupClient | None = None
        self._identity: t.Any = None  # the credential, closed with the group
        self._box: SandboxClient | None = None  # the user's sandbox, once found
        self._idle: int | None = None  # the idle limit the sandbox has now, when known
        self._kept: int | None = None  # the idle limit ``keep`` asked for; None: the harness's own
        self._preparing: asyncio.Task[t.Any] | None = None  # the task that prepares a new sandbox
        self._seen = 0.0  # when its last command ended: it is awake for a while after
        self._starting = asyncio.Lock()  # one search or creation at a time

    def _to_config(self) -> AcaSandboxConfig:
        return AcaSandboxConfig(
            subscription_id=self.subscription_id, resource_group=self.resource_group,
            sandbox_group=self.sandbox_group, region=self.region, storage_account=self.storage_account,
            disk=self.disk, cpu=self.cpu, memory=self.memory, networks=self.networks,
            extra_env=self.extra_env, freeze=self.freeze, delete_seconds=self.delete_seconds,
        )

    @classmethod
    def _from_config(cls, config: AcaSandboxConfig) -> AcaSandbox:  # type: ignore[override]
        return cls(**config.model_dump())

    def bind(self, identifier: str, variables: dict[str, str] | None = None) -> t.Self:
        """A copy for one user, with its own sandbox, connection and lock."""
        bound = super().bind(identifier, variables)
        bound._forget()
        return bound

    @property
    def name(self) -> str:
        """What the sandbox's label carries, and the name of the user's container."""
        if self.identifier is None:
            raise SandboxError("AcaSandbox has no user: call bind(identifier) first")
        return validate_id("identifier", self.identifier)

    async def execute_command(
        self,
        command: str,
        *,
        timeout: float = 60,
        stdin: bytes | None = None,
        harness: bool = False,
    ) -> CommandResult:
        """Run ``command`` with bash in the user's sandbox, waking or creating
        it if needed. `timeout` runs inside, so nothing is left running. The
        model's commands run with no capability; only ``harness`` work runs
        as root."""
        self._ready()
        from azure.core.exceptions import AzureError, HttpResponseError

        # 1. Only what we give is in its environment; its home is a folder it may write.
        variables = {"HOME": "/root" if harness else str(self.layout.tmp), "LANG": "C.UTF-8", **self.environment()}
        for key in variables:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                raise ValueError(f"{key!r} cannot be the name of an environment variable")
        given = " ".join(shlex.quote(f"{key}={value}") for key, value in variables.items())
        # 2. Input and output go through files: exec takes no stdin and cuts its output at 1 MB.
        mark = f"run-{short_id()}"  # an extra argument, only to find the command later
        folder = f"{IO}/{mark}"
        who = "" if harness else AS_AGENT
        line = (
            f"find {IO} -mindepth 1 -maxdepth 1 -mmin +{STALE_MINUTES} -exec rm -rf {{}} + 2>/dev/null; "
            f"mkdir -p {folder} && chmod 700 {folder} && "
            # Root opens the three files, before the command goes down to the model's user.
            f'{who}/usr/bin/env -i PATH="$PATH" {given} timeout -k 2 {timeout} bash -c {shlex.quote(command)} {mark} '
            f"< {f'{folder}/in' if stdin is not None else '/dev/null'} > {folder}/out 2> {folder}/err"
        )
        for attempt in (1, 2):
            box = await self._start()
            try:
                if stdin is not None:
                    await box.write_file(f"{folder}/in", stdin, mode=PRIVATE)
                ended = await box.exec(line, working_directory=HOME)
                stdout, stderr = await asyncio.gather(box.read_file(f"{folder}/out"), box.read_file(f"{folder}/err"))
            except asyncio.CancelledError:
                # Stopped from outside: the command would go on inside the sandbox.
                await asyncio.shield(self._kill(box, mark))
                raise
            except AzureError as error:
                # 3. It was deleted or fell asleep meanwhile: look for it again, once.
                self._box, self._seen = None, 0.0
                if attempt == 1 and isinstance(error, HttpResponseError) and error.status_code in GONE:
                    continue
                raise self._failed("run the command", error) from error
            self._seen = time.monotonic()
            timed_out = ended.exit_code in TIMED_OUT
            return CommandResult(
                stdout.decode("utf-8", "replace"), stderr.decode("utf-8", "replace"),
                None if timed_out else ended.exit_code, timed_out=timed_out,
            )
        raise SandboxError(f"Azure could not run the command of {self.name}")

    async def prepare(self) -> None:
        """Create ``.agent/`` as root; the model's user may write only the
        workspace, tmp and the tasks."""
        layout = self.layout
        await self._run(
            "create", **layout.skeleton(),
            open=[
                str(layout.workspace), str(layout.tmp), str(layout.tasks),
            ],
        )

    async def close(self) -> None:
        """Put the user's sandbox to sleep and leave Azure: it costs no running
        time and keeps its disk until Azure deletes it."""
        self._ready()
        from azure.core.exceptions import AzureError

        try:
            box = self._box or await self._find()
            if box is not None:
                await box.stop()
        except AzureError:
            pass  # it sleeps by itself at its idle limit
        group, identity = self._group, self._identity
        self._forget()
        if group is not None:
            await group.close()
            await identity.close()

    async def keep(self, seconds: float) -> None:
        """Azure puts the sandbox to sleep ``seconds`` after its last command."""
        self._ready()
        # Remembered: the next command must not put the harness's own limit back.
        self._kept = int(seconds)
        await self._start()

    async def remove(self) -> None:
        """Delete the user's sandbox and its disk. The Blob container stays."""
        self._ready()
        from azure.core.exceptions import AzureError, ResourceNotFoundError

        try:
            box = self._box or await self._find()
            if box is not None:
                await box.delete()
        except ResourceNotFoundError:
            pass  # Azure deleted it first
        except AzureError as error:
            raise self._failed("remove the sandbox", error) from error
        finally:
            self._box, self._seen = None, 0.0

    # -------- THE USER'S SANDBOX ---------------------------------------------------------
    async def _start(self) -> SandboxClient:
        """The user's sandbox, running and prepared, with the idle limit of
        the harness or the one ``keep`` asked for: an in-flight command counts
        as activity for Azure, so a long one needs no longer limit."""
        from azure.core.exceptions import AzureError, ResourceNotFoundError

        # 0. The commands that prepare a new sandbox: they are under the lock already.
        if self._preparing is asyncio.current_task():
            # Lost while it was prepared: said now, never a wait for our own lock.
            if self._box is None:
                raise SandboxError(f"Azure lost the new sandbox of {self.name} while it was prepared")
            return self._box
        idle = self._kept or int(setting.harness_sandbox_idle_seconds)
        async with self._starting:
            # 1. Used a moment ago: it is awake, and nothing is asked.
            awake = self._idle is not None and time.monotonic() - self._seen < self._idle - EARLY
            if self._box is not None and awake and self._idle == idle:
                return self._box
            try:
                # 2. Known or found by its label: a sleeping one is woken.
                box = self._box or await self._find()
                if box is not None:
                    try:
                        await box.ensure_running(timeout=WAKE)
                    except (ResourceNotFoundError, RuntimeError):
                        box = None  # deleted meanwhile: a new one is created
                # 3. Not there: create it on the user's container.
                new = box is None
                if box is None:
                    box = await self._create(idle)
                if self._idle != idle:
                    await self._limit(box, idle)
            except AzureError as error:
                raise self._failed("start the sandbox", error) from error
            self._box, self._seen = box, time.monotonic()
            # 4. A new one has no ``.agent/`` yet: no command runs in it before.
            if new:
                self._preparing = asyncio.current_task()
                try:
                    await self.prepare()
                finally:
                    self._preparing = None
            return box

    async def _create(self, idle: int) -> SandboxClient:
        """A new sandbox with the user's container as its workspace. The
        container is only named: a volume of the group points at it."""
        from azure.containerapps.sandbox import AzureBlobByoManagedIdentityAuth, SandboxVolume
        from azure.core.exceptions import ResourceNotFoundError

        group, name = self._connect(), self.name
        try:
            await group.get_volume(name)
        except ResourceNotFoundError:
            container = (
                f"/subscriptions/{self.subscription_id}/resourceGroups/{self.resource_group}/providers/"
                f"Microsoft.Storage/storageAccounts/{self.storage_account}/blobServices/default/containers/{name}"
            )
            await group.create_volume(
                name, type="AzureBlobByo", storage_container_resource_id=container,
                auth=AzureBlobByoManagedIdentityAuth(),
            )
        # "Memory": a sleeping sandbox keeps its processes, not only its disk.
        poller = t.cast("t.Any", await group.begin_create_sandbox(
            disk=self.disk, cpu=self.cpu, memory=self.memory, labels={OWNER: name},
            auto_suspend_seconds=idle, auto_suspend_mode="Memory", egress_policy=self._egress(),
            volumes=[SandboxVolume(volume_name=name, mountpoint=str(self.layout.workspace))],
        ))
        self._idle = None  # its delete time is not set yet
        box: SandboxClient = await poller.result()
        # Another program may have made one at the same moment: all keep the same, the rest go.
        kept = await self._find()
        if kept is not None and kept.sandbox_id != box.sandbox_id:
            await box.delete()
            await kept.ensure_running(timeout=WAKE)
            return kept
        return box

    async def _limit(self, box: SandboxClient, idle: int) -> None:
        """Sleep after ``idle`` seconds without a command; deleted ``delete_seconds``
        later, unless it freezes: its sleeping tasks must be there at the return."""
        from azure.containerapps.sandbox import AutoDeletePolicy, AutoSuspendPolicy, LifecyclePolicy

        await box.set_lifecycle_policy(LifecyclePolicy(
            auto_suspend=AutoSuspendPolicy(enabled=True, interval=idle, mode="Memory"),
            auto_delete=AutoDeletePolicy(enabled=not self.freeze, delete_interval_seconds=self.delete_seconds),
        ))
        self._idle = idle

    async def _find(self) -> SandboxClient | None:
        """The user's sandbox, by its label. It is not woken. Of several, the
        one with the lowest id: every program picks the same."""
        group = self._connect()
        found = [
            box.id async for box in group.list_sandboxes(labels={OWNER: self.name})
            if box.state not in ("Deleting", "Failed")
        ]
        return group.get_sandbox_client(min(found)) if found else None

    def _egress(self) -> EgressPolicy:
        """Closed to every host not listed; a listed one opens its subdomains too."""
        from azure.containerapps.sandbox import EgressHostRule, EgressPolicy

        hosts = [pattern for domain in self.networks for pattern in (domain, f"*.{domain}")]
        return EgressPolicy(default_action="Deny", host_rules=[EgressHostRule(pattern=host) for host in hosts])

    def _connect(self) -> SandboxGroupClient:
        """The group, entered with the Azure identity at the first call. A
        command may run as long as a sandbox lives, so the call waits that long."""
        if self._group is None:
            from azure.containerapps.sandbox import endpoint_for_region
            from azure.containerapps.sandbox.aio import SandboxGroupClient
            from azure.identity.aio import DefaultAzureCredential

            self._identity = DefaultAzureCredential()
            self._group = SandboxGroupClient(
                endpoint_for_region(self.region), self._identity, subscription_id=self.subscription_id,
                resource_group=self.resource_group, sandbox_group=self.sandbox_group,
                read_timeout=setting.harness_sandbox_seconds + WAKE,
            )
        return self._group

    def _ready(self) -> None:
        """Say what is missing in words, before anything of Azure is used:
        the user or the ``azure`` packages."""
        _ = self.name
        if importlib.util.find_spec("azure") is None or importlib.util.find_spec("azure.containerapps") is None:
            raise SandboxError("AcaSandbox needs the Azure packages: install max_ai[azure]")

    def _failed(self, what: str, error: Exception) -> SandboxError:
        """What the harness says; Azure's own words stay in the log."""
        logger.warning("Azure could not %s of %s: %s", what, self.identifier, error)
        status = getattr(error, "status_code", None)
        hint = (
            f": check that the container {self.name} exists in {self.storage_account} and that the "
            "group's identity may write it" if status == 500 else ""
        )
        return SandboxError(f"Azure could not {what} of {self.name} (status {status}){hint}")

    @staticmethod
    async def _kill(box: SandboxClient, mark: str) -> None:
        """Stop the command that carries ``mark``."""
        from azure.core.exceptions import AzureError

        try:
            await box.exec(f"bash -c {shlex.quote(KILL)} _ {mark}")
        except AzureError:
            pass


__all__ = ["AcaSandbox", "AcaSandboxConfig"]
