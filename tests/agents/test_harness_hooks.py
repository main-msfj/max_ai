import asyncio

from max_ai.agents import Agent
from max_ai.base.loop import LoopState
from max_ai.base.tools import ToolContext
from max_ai.capabilities.mcp import MCPClientManager
from max_ai.capabilities.mcp.task import MCPTask
from max_ai.capabilities.memory import LocalMemory
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.function_as_tool import FunctionAsTool
from max_ai.core.harness.hook import HarnessLoopHook
from max_ai.core.messages import AssistantMessage, ToolCall
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord
from max_ai.types.tools import ToolApprovalMode
from tests.middleware.fakes import FakeClient, get_weather, say


def record(path, name="write_file"):
    return ToolCallRecord(id="c1", tool_name=name, parameters={"path": path, "content": "x"})


def tool_ctx(tmp_path):
    sandbox = LocalSandbox(str(tmp_path))
    return ToolContext(RunContext(user_id="u", session_id="s"), sandbox), sandbox


async def test_the_loop_hook_renews_the_memory_index_after_a_compaction(tmp_path):
    # No sandbox is needed: the memory is on the host.
    (tmp_path / "u").mkdir()
    (tmp_path / "u" / "fact.md").write_text("---\ndescription: likes tea\ntype: user\n---\nTea.\n")
    ctx, state = RunContext(user_id="u", session_id="s"), LoopState()
    hook = HarnessLoopHook(memory=LocalMemory(tmp_path))
    await hook.after_compact(ctx, state)
    assert ctx.memory_index == "- fact (user): likes tea"
    assert await HarnessLoopHook().notes(ctx, state) == []


async def test_a_background_task_that_ended_is_told_once(tmp_path):
    sandbox = LocalSandbox(root=str(tmp_path)).bind("u")
    await sandbox.prepare()
    hook, state = HarnessLoopHook(sandbox=sandbox), LoopState()
    ctx = RunContext(user_id="u", session_id="s")
    ctx.tasks[await sandbox.start_task("s", "sleep 30", str(tmp_path))] = "sleep 30"
    ctx.tasks[await sandbox.start_task("s", "echo one; echo two; exit 3", str(tmp_path))] = "echo"
    for _ in range(100):
        if (await sandbox.tasks("s", "2"))[0].state != "running":
            break
        await asyncio.sleep(0.05)
    # A task that failed, or was lost, asks the user before it runs again; a stopped one does not.
    AGAIN = HarnessLoopHook.BACKGROUND_AGAIN
    # The one that ended is told with how it ended and what it printed; the other stays,
    # and on the first model call of the turn it is said to be still running.
    assert await hook.notes(ctx, state) == [
        "Background task 1 is still running.\nCommand: sleep 30",
        "Background task 2: done, exit code 3.\nCommand: echo\nIts last lines:\none\ntwo" + AGAIN,
    ]
    assert ctx.tasks == {"1": "sleep 30"}
    # Later in the same turn it is not said again.
    state.iteration = 2
    assert await hook.notes(ctx, state) == []
    # Stopped from outside, and one whose folder is gone: each told, then forgotten.
    await sandbox.stop_task("s", "1")
    ctx.tasks["7"] = "make all"
    assert await hook.notes(ctx, state) == [
        "Background task 1: stopped.\nCommand: sleep 30\nIts last lines:\n(it printed nothing)",
        "Background task 7 is no longer in the sandbox; how it ended was lost.\nCommand: make all" + AGAIN,
    ]
    assert ctx.tasks == {}


async def test_a_running_task_is_told_once_in_each_turn(tmp_path):
    sandbox = LocalSandbox(root=str(tmp_path))
    box = sandbox.bind("u")
    await box.prepare()
    ctx = RunContext(user_id="u", session_id="s")
    ctx.tasks[await box.start_task("s", "sleep 30", str(tmp_path))] = "sleep 30"
    # The first turn calls the model twice, the second once.
    weather = ToolCall(id="c1", tool_name="get_weather", parameters={"city": "Quito"})
    asks = AssistantMessage(source="llm", content="", tool_calls=[weather])
    client = FakeClient(asks, say("Sunny."), say("Hi."))
    tool = FunctionAsTool(get_weather, approval_mode=ToolApprovalMode.AUTO_APPROVED)
    agent = Agent("a", "d", "i", client, toolset=[tool], sandbox=sandbox)

    def told() -> int:
        return sum("Background task 1 is still running." in message.text() for message in ctx.messages)

    await agent.run("the weather?", ctx)
    assert client.calls == 2 and told() == 1
    await agent.run("hello", ctx)
    assert client.calls == 3 and told() == 2
    await box.stop_task("s", "1")
    await agent.close()


async def test_where_a_pause_keeps_the_processes_a_running_task_is_said_to_have_slept(tmp_path):
    class Sleeping(LocalSandbox):
        freeze = True  # stands for E2B: only the flag is looked at

    sandbox = Sleeping(root=str(tmp_path)).bind("u")
    await sandbox.prepare()
    hook, ctx = HarnessLoopHook(sandbox=sandbox), RunContext(user_id="u", session_id="s")
    ctx.tasks[await sandbox.start_task("s", "sleep 30", str(tmp_path))] = "sleep 30"
    assert await hook.notes(ctx, LoopState()) == [
        "Background task 1 is still running: it sleeps while the sandbox is off and goes on now.\n"
        "Command: sleep 30"
    ]
    await sandbox.stop_task("s", "1")


async def test_the_sandbox_is_asked_about_tasks_only_when_some_are_pending(tmp_path, caplog):
    class Counts(LocalSandbox):
        asked = 0

        async def tasks(self, session_id, task_id=None, lines=20):
            type(self).asked += 1
            raise RuntimeError("the sandbox is down")

    hook, state = HarnessLoopHook(sandbox=Counts(str(tmp_path))), LoopState()
    ctx = RunContext(user_id="u", session_id="s")
    assert await hook.notes(ctx, state) == [] and Counts.asked == 0
    # A sandbox that fails does not break the turn, and the task is asked for again.
    ctx.tasks["1"] = "sleep 30"
    assert await hook.notes(ctx, state) == [] and await hook.notes(ctx, state) == []
    assert Counts.asked == 2 and ctx.tasks == {"1": "sleep 30"}


async def test_an_mcp_task_whose_result_was_lost_asks_before_it_runs_again():
    task = MCPTask(task_id="t1", server_id="srv", tool_name="build")

    class Lost(MCPClientManager):
        async def collect_tasks(self, ctx, keep=False):
            return [(task, None)]

    ctx = RunContext(user_id="u", session_id="s", mcp_tasks={"t1": task.model_dump()})
    hook = HarnessLoopHook(mcp=Lost())
    assert await hook.notes(ctx, LoopState()) == [
        HarnessLoopHook.TASK_LOST.format(tool="build") + HarnessLoopHook.BACKGROUND_AGAIN,
    ]
    # Told once: the hook forgets it when its note is written.
    assert ctx.mcp_tasks == {}
