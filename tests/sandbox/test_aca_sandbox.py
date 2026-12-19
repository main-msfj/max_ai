"""AcaSandbox: one sandbox in Azure Container Apps per user. The tests that
create a sandbox need the Azure variables and are ``integration``: they cost money."""

import asyncio
import importlib.util
import os
import types

import pytest
from dotenv import load_dotenv

pytest.importorskip("azure.containerapps.sandbox")

from azure.core.exceptions import HttpResponseError, ResourceNotFoundError  # noqa: E402

from max_ai.base.sandbox import SandboxCore  # noqa: E402
from max_ai.capabilities.sandbox.aca import AcaSandbox  # noqa: E402
from max_ai.capabilities.sandbox.aca.layout import AS_AGENT, OWNER  # noqa: E402
from max_ai.errors.sandbox import SandboxError  # noqa: E402

load_dotenv()
NAMES = ("AZURE_SUBSCRIPTION_ID", "AZURE_RESOURCE_GROUP", "AZURE_SANDBOX_GROUP", "AZURE_REGION", "AZURE_STORAGE_WORKSPACE")
needs_azure = pytest.mark.skipif(
    not all(os.environ.get(name) for name in (*NAMES, "AZURE_CLIENT_ID", "TEST_USER_ID")),
    reason="the Azure variables or TEST_USER_ID are not set",
)


def sandbox(**options) -> AcaSandbox:
    return AcaSandbox("sub-1", "rg-1", "group-1", "japaneast", "account1", **options)


# -------- without Azure: a group kept in memory -------------------------------------
class Box:
    """What ``AcaSandbox`` uses of a ``SandboxClient``."""

    def __init__(self, group: "Group", sandbox_id: str) -> None:
        self.group, self.sandbox_id, self.files, self.lines, self.limits = group, sandbox_id, {}, [], []

    async def delete(self) -> None:
        self.group.boxes.remove(self)

    async def ensure_running(self, timeout: int) -> None:
        if self not in self.group.boxes:
            raise ResourceNotFoundError("gone")

    async def write_file(self, path: str, content: bytes, mode: str) -> None:
        self.files[path] = content

    async def exec(self, line: str, working_directory: str | None = None):
        if self not in self.group.boxes:
            error = HttpResponseError("gone")
            error.status_code = 404
            raise error
        self.lines.append(line)
        return types.SimpleNamespace(exit_code=0)

    async def read_file(self, path: str) -> bytes:
        return b'{"ok": true}' if path.endswith("/out") else b""  # what the script of the harness answers

    async def set_lifecycle_policy(self, policy) -> None:
        self.limits.append((policy.auto_suspend.interval, policy.auto_suspend.mode, policy.auto_delete.delete_interval_seconds))
        self.deleted_by_azure = policy.auto_delete.enabled


class Group:
    """What ``AcaSandbox`` uses of a ``SandboxGroupClient``."""

    def __init__(self) -> None:
        self.boxes: list[Box] = []
        self.volumes: dict[str, str] = {}
        self.created: list[dict] = []
        self.rival = False  # True: another program creates one at the same moment

    async def list_sandboxes(self, labels: dict[str, str]):
        for box in self.boxes:
            yield types.SimpleNamespace(id=box.sandbox_id, state="Running")

    def get_sandbox_client(self, sandbox_id: str) -> Box:
        return next(box for box in self.boxes if box.sandbox_id == sandbox_id)

    async def get_volume(self, name: str) -> str:
        if name not in self.volumes:
            raise ResourceNotFoundError("no volume")
        return self.volumes[name]

    async def create_volume(self, name: str, *, type: str, storage_container_resource_id: str, auth) -> None:
        self.volumes[name] = storage_container_resource_id

    async def begin_create_sandbox(self, **options):
        self.created.append(options)
        # Ids come down, so one made later by "another program" is not the lowest.
        made = Box(self, f"id-{9 - len(self.created)}")
        self.boxes.append(made)
        if self.rival:
            self.boxes.append(Box(self, "id-0"))

        async def result() -> Box:
            return made

        return types.SimpleNamespace(result=result)


def bound(**options) -> tuple[AcaSandbox, Group]:
    made, group = sandbox(**options).bind("user-1", {"MY_VARIABLE": "x y"}), Group()
    made._group = group  # type: ignore[assignment]
    return made, group


def test_an_identifier_cannot_be_a_path():
    with pytest.raises(ValueError):
        sandbox().bind("../x").name


async def test_it_needs_a_user():
    with pytest.raises(SandboxError, match="bind"):
        await sandbox().execute_command("true")


async def test_without_the_azure_packages_it_says_how_to_install_them(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SandboxError, match=r"max_ai\[azure\]"):
        await sandbox().bind("user-1").execute_command("true")


def test_it_is_stored_whole_and_built_again():
    stored = sandbox(networks=["pypi.org"], delete_seconds=600).serialize()
    assert stored.config["storage_account"] == "account1" and stored.config["delete_seconds"] == 600
    again = SandboxCore.deserialize(stored.model_dump())
    assert isinstance(again, AcaSandbox) and again.networks == ["pypi.org"] and again.region == "japaneast"


async def test_a_new_sandbox_is_made_on_the_users_container_and_closed_to_the_network():
    made, group = bound(networks=["pypi.org"])
    await made.execute_command("true")
    asked = group.created[0]
    # The container is only named: the volume points at it, and it is the workspace.
    assert group.volumes["user-1"].endswith("/storageAccounts/account1/blobServices/default/containers/user-1")
    assert (asked["volumes"][0].volume_name, asked["volumes"][0].mountpoint) == ("user-1", "/home/agent/.agent/workspace")
    assert asked["labels"] == {OWNER: "user-1"} and asked["auto_suspend_mode"] == "Memory"
    policy = asked["egress_policy"]
    assert policy.default_action == "Deny" and [rule.pattern for rule in policy.host_rules] == ["pypi.org", "*.pypi.org"]
    # It sleeps at the harness's idle limit and is deleted 300 seconds later.
    assert group.boxes[0].limits == [(90, "Memory", 300)]


async def test_the_models_command_goes_down_to_a_user_without_powers_and_the_harness_one_does_not():
    made, group = bound()
    result = await made.execute_command("echo hi", stdin=b"typed")
    await made.execute_command("echo hi", harness=True)
    prepared, model, harness = group.boxes[0].lines
    assert '"op": "create"' in prepared and AS_AGENT not in prepared
    assert AS_AGENT in model and AS_AGENT not in harness
    # Only what we give is in the environment; the input is a file only root reads.
    assert "env -i" in model and "'MY_VARIABLE=x y'" in model and "HOME=/home/agent/.agent/tmp" in model
    assert "HOME=/root" in harness and list(group.boxes[0].files.values()) == [b"typed"]
    assert result.stdout == '{"ok": true}' and result.exit_code == 0


async def test_a_sandbox_azure_deleted_meanwhile_is_made_again_once():
    made, group = bound()
    await made.execute_command("true")
    group.boxes.clear()  # Azure deleted it after its idle time
    assert (await made.execute_command("true")).exit_code == 0
    assert len(group.created) == 2 and len(group.boxes) == 1
    # The new one got its ``.agent/`` before the command ran in it.
    first, second = group.boxes[0].lines
    assert '"op": "create"' in first and second.count("true") and '"op"' not in second


async def test_a_new_sandbox_lost_while_it_is_prepared_fails_and_never_hangs():
    made, group = bound()
    create = group.begin_create_sandbox

    async def lost(**options):
        poller = await create(**options)
        box = await poller.result()

        async def result() -> Box:
            # Found by its label, then gone before its first command.
            box.exec = types.MethodType(gone, box)  # type: ignore[method-assign]
            return box

        return types.SimpleNamespace(result=result)

    async def gone(self: Box, line: str, working_directory: str | None = None):
        error = HttpResponseError("gone")
        error.status_code = 404
        raise error

    group.begin_create_sandbox = lost  # type: ignore[method-assign]
    with pytest.raises(SandboxError, match="lost"):
        await asyncio.wait_for(made.execute_command("true"), 5)
    # The next command starts clean: nothing was left locked.
    group.begin_create_sandbox = create  # type: ignore[method-assign]
    group.boxes.clear()
    assert (await asyncio.wait_for(made.execute_command("true"), 5)).exit_code == 0


async def test_what_keep_asked_for_stays_after_the_next_command():
    made, group = bound()
    await made.execute_command("true")
    await made.keep(330)
    await made.execute_command("true")
    assert [limit[0] for limit in group.boxes[0].limits] == [90, 330]
    # Back to the harness's own time when the agent says so.
    await made.keep(90)
    assert [limit[0] for limit in group.boxes[0].limits] == [90, 330, 90]


async def test_a_sandbox_that_freezes_is_not_deleted_by_azure():
    made, group = bound(freeze=True)
    await made.execute_command("true")
    assert group.boxes[0].deleted_by_azure is False
    made, group = bound()
    await made.execute_command("true")
    assert group.boxes[0].deleted_by_azure is True


async def test_removing_a_sandbox_azure_already_deleted_is_not_an_error():
    made, group = bound()
    await made.execute_command("true")
    box = group.boxes[0]
    group.boxes.clear()

    async def gone() -> None:
        raise ResourceNotFoundError("gone")

    box.delete = gone  # type: ignore[method-assign]
    made._box = box  # type: ignore[assignment]
    await made.remove()
    assert made._box is None


async def test_two_programs_that_create_at_once_end_with_the_same_sandbox():
    made, group = bound()
    group.rival = True
    await made.execute_command("true")
    # Ours was the higher id: it is deleted, and the command ran in the other one.
    assert [box.sandbox_id for box in group.boxes] == ["id-0"] and len(group.boxes[0].lines) == 2


# -------- with Azure -------------------------------------------------------------------
@pytest.fixture
async def aca():
    """The test user's sandbox, deleted after the test with the volume that names its container."""
    made = AcaSandbox(*(os.environ[name] for name in NAMES), networks=["pypi.org"]).bind(
        os.environ["TEST_USER_ID"], {"MY_VARIABLE": "x"}
    )
    await made.remove()
    yield made
    await made.execute_command("rm -rf .agent/workspace/test-session")
    await made.remove()
    await made._connect().delete_volume(made.name)
    await made.close()


@needs_azure
@pytest.mark.integration
async def test_commands_run_in_the_users_sandbox_without_privileges(aca, skill_archive):
    await aca.prepare()
    await aca.install_skill("pdf", "k1", skill_archive({"SKILL.md": b"# pdf"}))
    result = await aca.execute_command("pwd; id -u; echo $MY_VARIABLE; ls .agent")
    assert result.stdout.split() == [
        "/home/agent", "1000", "x", "setting.json", "skills", "tasks", "tmp", "workspace",
    ]
    assert (await aca.execute_command("cat", stdin=b"hello")).stdout == "hello"
    assert (await aca.execute_command("exit 3")).exit_code == 3
    assert (await aca.execute_command("sleep 30", timeout=2)).timed_out
    # More than the megabyte Azure's own exec gives back.
    assert len((await aca.execute_command("head -c 2000000 /dev/zero | tr '\\0' x")).stdout) == 2_000_000
    # What is root's stays root's.
    for command in ("cat .agent/setting.json", "touch .agent/skills/pdf/x", "touch /home/agent/x", "rm -rf .agent/skills"):
        assert (await aca.execute_command(command)).exit_code != 0
    assert (await aca.execute_command("cat .agent/skills/pdf/SKILL.md")).stdout == "# pdf"
    # Only the listed hosts answer.
    seen = (await aca.execute_command(
        "for u in https://pypi.org/simple/ https://example.com/; do curl -s -m 8 -o /dev/null -w '%{http_code} ' $u; done"
    )).stdout.split()
    assert seen == ["200", "403"]


@needs_azure
@pytest.mark.integration
async def test_the_workspace_outlives_the_sandbox_and_the_rest_does_not(aca, skill_archive):
    await aca.prepare()
    await aca.install_skill("pdf", "k1", skill_archive({"SKILL.md": b"# pdf"}))
    await aca.upload_file("test-session", "notes.txt", b"kept")
    # 1. Asleep: the next command wakes it, with everything.
    await aca.close()
    assert (await aca.execute_command("ls .agent/skills")).stdout.split() == ["pdf"]
    # 2. Deleted: a new one has the user's files, and its skills are installed again.
    await aca.remove()
    await aca.prepare()
    assert await aca.download_file("test-session", "notes.txt") == b"kept"
    assert await aca.outdated_skills({"pdf": "k1"}) == ["pdf"]
