"""E2BSandbox: one machine in E2B per user. The tests that create a machine
need ``E2B_API_KEY`` and are ``integration``: they cost money."""

import asyncio
import importlib.util
import os
import time

import pytest
from dotenv import load_dotenv

from max_ai.base.sandbox import SandboxCore
from max_ai.capabilities.sandbox.e2b import E2BSandbox
from max_ai.errors.sandbox import SandboxError

load_dotenv()
needs_e2b = pytest.mark.skipif(
    not os.environ.get("E2B_API_KEY") or importlib.util.find_spec("e2b") is None,
    reason="E2B_API_KEY is not set or the e2b extra is not installed",
)
FETCH = "python3 -c \"import urllib.request as u; print(u.urlopen('{}', timeout=15).status)\""


async def until(check, seconds: float) -> bool:
    """Ask ``check`` every 3 seconds until it says yes, for ``seconds`` at most."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if await check():
            return True
        await asyncio.sleep(3)
    return await check()


@pytest.fixture
async def e2b(request):
    """Bound sandboxes whose machines are deleted after the test."""
    made: list[E2BSandbox] = []

    def build(**options) -> E2BSandbox:
        name = f"test-{request.node.name.replace('_', '-')[:40]}-{len(made)}"
        made.append(E2BSandbox(**options).bind(name, {"MY_VARIABLE": "x"}))
        return made[-1]

    yield build
    for sandbox in made:
        await sandbox.remove()


# -------- without E2B ------------------------------------------------------------
def test_an_identifier_cannot_be_a_path():
    with pytest.raises(ValueError):
        E2BSandbox().bind("../x").name


async def test_it_needs_a_user():
    with pytest.raises(SandboxError, match="bind"):
        await E2BSandbox().execute_command("true")


async def test_it_needs_the_key_and_says_which_variable(monkeypatch):
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    with pytest.raises(SandboxError, match="NO_SUCH_KEY"):
        await E2BSandbox(api_key_env="NO_SUCH_KEY").bind("user-1").execute_command("true")


async def test_without_the_e2b_package_it_says_how_to_install_it(monkeypatch):
    monkeypatch.setenv("E2B_API_KEY", "e2b_secret")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SandboxError, match=r"max_ai\[e2b\]"):
        await E2BSandbox().bind("user-1").execute_command("true")


def test_it_is_stored_with_the_name_of_the_key_never_the_key(monkeypatch):
    monkeypatch.setenv("E2B_API_KEY", "e2b_secret")
    stored = E2BSandbox(networks=["pypi.org"]).serialize()
    assert stored.config == {
        "networks": ["pypi.org"], "api_key_env": "E2B_API_KEY", "extra_env": [],
        "freeze": False,
    }
    assert "e2b_secret" not in stored.model_dump_json()
    again = SandboxCore.deserialize(stored.model_dump())
    assert isinstance(again, E2BSandbox) and again.networks == ["pypi.org"]


# -------- with E2B ---------------------------------------------------------------
@needs_e2b
@pytest.mark.integration
async def test_commands_run_in_the_users_machine(e2b, monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "secret-value")
    monkeypatch.setenv("OTHER_KEY", "other-value")
    sandbox = e2b(extra_env=["MY_API_KEY"])
    await sandbox.prepare()
    result = await sandbox.execute_command("pwd; echo $MY_VARIABLE; ls .agent")
    assert result.stdout.split() == [
        "/home/agent", "x", "setting.json", "skills", "tasks", "tmp", "workspace",
    ]
    assert (await sandbox.execute_command("cat", stdin=b"hello")).stdout == "hello"
    assert (await sandbox.execute_command("exit 3")).exit_code == 3
    # The E2B key stays on this machine.
    seen = (await sandbox.execute_command("env")).stdout
    assert "E2B_API_KEY" not in seen and "other-value" not in seen
    # Only what extra_env names comes from this machine.
    assert "MY_API_KEY=secret-value" in seen


@needs_e2b
@pytest.mark.integration
async def test_the_model_s_commands_have_no_privileges(e2b, skill_archive):
    sandbox = e2b()
    await sandbox.prepare()
    layout = sandbox.layout
    await sandbox.install_skill("pdf", "k1", skill_archive({"SKILL.md": b"# pdf"}))
    assert (await sandbox.execute_command("id -un")).stdout.strip() == "agent"

    # It writes where it works...
    for folder in (layout.workspace, layout.tmp):
        wrote = await sandbox.execute_command(f"mkdir -p {folder}/s1 && echo x > {folder}/s1/a.txt")
        assert wrote.exit_code == 0, wrote.stderr
    # ...and nowhere the harness decides from, nor in the system.
    for command in (
        "sudo -n true",
        f"echo '{{}}' > {layout.settings}",
        f"rm {layout.settings}",
        f"cat {layout.settings}",  # its rules are not its to read either
        f"echo x >> {layout.skills}/pdf/SKILL.md",
        f"mv {layout.root} {layout.root}.old",
        "touch /usr/bin/python3",
    ):
        refused = await sandbox.execute_command(command)
        assert refused.exit_code != 0, command
    # What the harness wrote there is as it left it.
    assert (await sandbox.installed_skills())["pdf"]["key"] == "k1"
    assert (await sandbox.execute_command(f"cat {layout.skills}/pdf/SKILL.md")).stdout == "# pdf"


@needs_e2b
@pytest.mark.integration
async def test_a_stopped_command_leaves_nothing_running(e2b):
    sandbox = e2b()
    count = "sleep 1; grep -l sleep /proc/[0-9]*/comm | wc -l"
    # 1. Stopped by its timeout.
    result = await sandbox.execute_command("sleep 300 & sleep 300", timeout=1)
    assert result.timed_out and result.exit_code is None
    assert (await sandbox.execute_command(count)).stdout.strip() == "0"
    # 2. Cancelled from outside.
    running = asyncio.create_task(sandbox.execute_command("sleep 300 & sleep 300", timeout=120))
    await asyncio.sleep(3)
    running.cancel()
    await asyncio.gather(running, return_exceptions=True)
    assert running.cancelled()
    assert (await sandbox.execute_command(count)).stdout.strip() == "0"


@needs_e2b
@pytest.mark.integration
async def test_files_survive_a_close_and_another_process_finds_the_machine(e2b):
    sandbox = e2b()
    await sandbox.prepare()
    await sandbox.upload_file("s1", "a.bin", b"\x00\xff")
    await sandbox.close()
    # A new object, as after a restart: it knows only the identifier.
    again = E2BSandbox().bind(sandbox.name)
    size = await again.execute_command("wc -c < .agent/workspace/s1/a.bin")
    assert size.stdout.strip() == "2"


@needs_e2b
@pytest.mark.integration
async def test_the_machine_pauses_by_itself_and_the_next_command_wakes_it(e2b, monkeypatch):
    from e2b import AsyncSandbox, SandboxQuery, SandboxState

    from max_ai.config import setting

    monkeypatch.setattr(setting, "harness_sandbox_idle_seconds", 15)
    sandbox = e2b()
    await sandbox.prepare()
    await sandbox.upload_file("s1", "a.txt", b"kept")

    async def state() -> list[str]:
        query = SandboxQuery(metadata={"max_ai": sandbox.name}, state=[SandboxState.RUNNING])
        return [box.sandbox_id for box in await AsyncSandbox.list(query=query).next_items()]

    # 1. The turn ends and nobody uses it: it stops running. (A command alone keeps it
    #    on for as long as that command may run; the end of the turn says the idle time.)
    assert await state()
    await sandbox.keep(setting.harness_sandbox_idle_seconds)
    async def off() -> bool:
        return await state() == []

    assert await until(off, 60)
    # 2. The next command wakes it, with the user's files.
    read = await sandbox.execute_command(f"cat {sandbox.layout.workspace}/s1/a.txt")
    assert read.stdout == "kept"


@needs_e2b
@pytest.mark.integration
async def test_a_task_sleeps_with_the_machine_and_goes_on_when_it_wakes(e2b, monkeypatch):
    from e2b import AsyncSandbox, SandboxQuery, SandboxState

    from max_ai.config import setting

    monkeypatch.setattr(setting, "harness_sandbox_idle_seconds", 15)
    monkeypatch.setattr(setting, "harness_task_seconds", 20)
    sandbox = e2b(freeze=True)
    await sandbox.prepare()
    work = sandbox.session_paths("s1")["workspace"]
    await sandbox.execute_command(f"mkdir -p {work}")
    await sandbox.start_task("s1", "for i in $(seq 1 600); do echo $i; sleep 1; done", work)

    async def running() -> bool:
        query = SandboxQuery(metadata={"max_ai": sandbox.name}, state=[SandboxState.RUNNING])
        return bool(await AsyncSandbox.list(query=query).next_items())

    async def count() -> int:
        (task,) = await sandbox.tasks("s1", lines=1)
        assert task.state == "running"
        return int(task.output.strip())

    # 1. The harness says how long to stay on: longer, then shorter.
    await sandbox.keep(200)
    box = sandbox._box
    assert box is not None
    assert (await box.get_info()).end_at.timestamp() - time.time() > 150
    await sandbox.keep(15)
    assert (await box.get_info()).end_at.timestamp() - time.time() < 30
    # 2. Nobody comes: the machine sleeps, the task with it, well past the task time.
    async def asleep() -> bool:
        return not await running()

    assert await until(asleep, 90)
    await asyncio.sleep(20)  # asleep well past the task time
    # 3. A command wakes it: the task still runs, and counted only while awake.
    before = await count()
    assert before < 45

    async def counted() -> bool:
        return await count() > before

    assert await until(counted, 20)


@needs_e2b
@pytest.mark.integration
async def test_a_host_that_watches_lets_the_machine_sleep_with_its_task(monkeypatch):
    from e2b import AsyncSandbox, SandboxQuery, SandboxState

    from max_ai.agents import Agent
    from max_ai.background import BackgroundWatcher
    from max_ai.base.sandbox import TaskStatus
    from max_ai.capabilities.tools.bash import BashTool
    from max_ai.config import setting
    from max_ai.types.run_context import RunContext
    from tests.middleware.fakes import FakeClient, say

    monkeypatch.setattr(setting, "harness_sandbox_idle_seconds", 15)
    monkeypatch.setattr(setting, "harness_task_seconds", 60)
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 2)
    monkeypatch.setattr(setting, "harness_task_watch_max_seconds", 30)
    user = f"test-watch-{int(time.time())}"
    agent = Agent("a", "d", "i", FakeClient(say("ok")), toolset=[BashTool()],
                  sandbox=E2BSandbox(freeze=True))
    ctx = RunContext(user_id=user, session_id="s1")

    async def running() -> bool:
        query = SandboxQuery(metadata={"max_ai": user}, state=[SandboxState.RUNNING])
        return bool(await AsyncSandbox.list(query=query).next_items())

    try:
        # 1. A turn leaves a task running: its end tells the machine the task time.
        box = await agent._sandbox(ctx)
        assert isinstance(box, E2BSandbox)
        work = box.session_paths("s1")["workspace"]
        await box.execute_command(f"mkdir -p {work}")
        command = "for i in $(seq 1 600); do echo $i; sleep 1; done"
        ctx.tasks[await box.start_task("s1", command, work)] = command
        assert [event async for event in agent.run_stream_events("hi", ctx)]
        ended = time.time()
        assert box._box is not None
        end = (await box._box.get_info()).end_at.timestamp()
        # 2. The host watches: looks at 2, 6, 14, 30 and 60 s, then says it still runs and stops.
        told = [task async for task in BackgroundWatcher(agent).watch(ctx)]
        assert [task.state for task in told] == [TaskStatus.RUNNING]
        assert 60 <= time.time() - ended < 85
        # 3. Its looks did not keep the machine on: its end is where the turn left it
        #    (a look near the end may move it a few seconds), and it sleeps at it.
        after = (await box._box.get_info()).end_at.timestamp()
        assert after - end < 20
        left = after - time.time()
        async def asleep() -> bool:
            return not await running()

        assert await until(asleep, max(left, 0) + 40)
        await asyncio.sleep(30)  # asleep a while: that time must not be counted
        # 4. The user comes back: the task still runs, and counted only while awake.
        (task,) = await box.tasks("s1", lines=1)
        assert task.state is TaskStatus.RUNNING
        assert int(task.output.strip()) < time.time() - ended - 15
    finally:
        await agent.close()
        await E2BSandbox().bind(user).remove()


@needs_e2b
@pytest.mark.integration
async def test_without_networks_there_is_no_network_and_with_them_only_those(e2b):
    closed = await e2b().execute_command(FETCH.format("https://pypi.org"), timeout=30)
    assert closed.exit_code != 0
    sandbox = e2b(networks=["pypi.org"])
    assert (await sandbox.execute_command(FETCH.format("https://pypi.org"))).stdout.strip() == "200"
    assert (await sandbox.execute_command(FETCH.format("https://example.com"), timeout=30)).exit_code != 0


def test_freeze_is_off_until_asked_and_is_saved_with_the_sandbox():
    assert E2BSandbox().freeze is False
    kept = E2BSandbox(freeze=True)
    assert kept._to_config().freeze is True
    assert E2BSandbox._from_config(kept._to_config()).bind("ana").freeze is True


@needs_e2b
@pytest.mark.integration
async def test_a_task_that_ends_gives_the_machine_back_its_idle_time(monkeypatch):
    from max_ai.agents import Agent
    from max_ai.background import BackgroundWatcher
    from max_ai.base.sandbox import TaskStatus
    from max_ai.capabilities.tools.bash import BashTool
    from max_ai.config import setting
    from max_ai.types.run_context import RunContext
    from tests.middleware.fakes import FakeClient, say

    monkeypatch.setattr(setting, "harness_sandbox_idle_seconds", 15)
    monkeypatch.setattr(setting, "harness_task_seconds", 20)
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 2)
    monkeypatch.setattr(setting, "harness_task_watch_max_seconds", 5)
    user = f"test-time-{int(time.time())}"
    agent = Agent("a", "d", "i", FakeClient(say("ok"), say("ok"), say("ok"), say("ok")),
                  toolset=[BashTool()], sandbox=E2BSandbox())
    ctx = RunContext(user_id=user, session_id="s1")

    async def left() -> float:
        assert isinstance(box, E2BSandbox) and box._box is not None
        return (await box._box.get_info()).end_at.timestamp() - time.time()

    try:
        box = await agent._sandbox(ctx)
        work = box.session_paths("s1")["workspace"]
        await box.execute_command(f"mkdir -p {work}")
        # 1. A turn leaves a short task: the machine stays on for the task time and one look.
        ctx.tasks[await box.start_task("s1", "sleep 4; echo finished", work)] = "sleep 4"
        assert [event async for event in agent.run_stream_events("hi", ctx)]
        # One second more than asked: E2B's clock and this one are not the same.
        assert 15 < await left() <= 26
        # 2. The watcher sees it ended, and the turn that tells the model gives the time back.
        told = [task async for task in BackgroundWatcher(agent).watch(ctx)]
        assert [task.state for task in told] == [TaskStatus.DONE]
        assert [event async for event in agent.tell_background(ctx)]
        assert ctx.tasks == {} and await left() <= 16
        # 3. A task that does not end in its time is stopped there, and the same happens.
        ctx.tasks[await box.start_task("s1", "sleep 300", work)] = "sleep 300"
        assert [event async for event in agent.run_stream_events("hi", ctx)]
        told = [task async for task in BackgroundWatcher(agent).watch(ctx)]
        assert [task.state for task in told] == [TaskStatus.CAP]
        assert [event async for event in agent.tell_background(ctx)]
        assert ctx.tasks == {} and await left() <= 16
    finally:
        await agent.close()
        await E2BSandbox().bind(user).remove()
