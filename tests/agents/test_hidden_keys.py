"""The values of the keys a sandbox gives its commands never reach the model."""

from __future__ import annotations

from max_ai.base.tools import ToolContext
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.bash import BashTool
from max_ai.core.harness.hook import HarnessToolHook
from max_ai.core.harness.permission import AgentPolicy
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord, ToolResult

KEY = "sk-live-4f9a1c7e22"
VARIABLES = {"OPENAI_API_KEY": KEY, "GITHUB_TOKEN": KEY + "-longer", "DATA_DIR": "/work/data-folder", "DB_PASSWORD": "dev"}


def context(tmp_path, variables: dict[str, str] | None = None) -> ToolContext:
    box = LocalSandbox(root=str(tmp_path)).bind("u", VARIABLES if variables is None else variables)
    return ToolContext(RunContext(user_id="u", session_id="s"), sandbox=box)


async def shown(tmp_path, result: ToolResult, hook: HarnessToolHook | None = None) -> ToolResult:
    """``result`` as the model gets it."""
    hook = hook or HarnessToolHook()
    record = ToolCallRecord(id="c1", tool_name="bash", parameters={"command": "grep -r KEY ."})
    react = hook.after if result.success else hook.failed
    return await react(BashTool(), record, context(tmp_path), result)


async def test_the_value_of_a_key_becomes_its_name(tmp_path):
    result = ToolResult(tool_call_id="c1", success=True, result=f".env:OPENAI_API_KEY={KEY}\nok")
    assert (await shown(tmp_path, result)).result == ".env:OPENAI_API_KEY=<redacted:OPENAI_API_KEY>\nok"


async def test_an_error_and_a_result_that_is_not_text_are_hidden_too(tmp_path):
    failed = ToolResult(tool_call_id="c1", success=False, error=f"401 for {KEY}")
    assert (await shown(tmp_path, failed)).error == "401 for <redacted:OPENAI_API_KEY>"
    data = ToolResult(tool_call_id="c1", success=True, result={"env": {"k": KEY}})
    assert (await shown(tmp_path, data)).result == '{"env": {"k": "<redacted:OPENAI_API_KEY>"}}'


async def test_the_longest_key_is_hidden_first(tmp_path):
    result = ToolResult(tool_call_id="c1", success=True, result=f"{KEY}-longer and {KEY}")
    assert (await shown(tmp_path, result)).result == "<redacted:GITHUB_TOKEN> and <redacted:OPENAI_API_KEY>"


async def test_only_keys_are_hidden_and_a_result_without_one_is_not_touched(tmp_path):
    # A variable that is not a key by its name, and a key too short to be one.
    plain = ToolResult(tool_call_id="c1", success=True, result={"path": "/work/data-folder/a.csv", "mode": "dev"})
    assert (await shown(tmp_path, plain)).result == {"path": "/work/data-folder/a.csv", "mode": "dev"}


async def test_the_copy_saved_of_a_long_result_has_no_key(tmp_path):
    hook = HarnessToolHook()
    hook.max_result_chars = 1_000
    lines = "\n".join([f"line {number} {KEY}" for number in range(400)])
    result = await shown(tmp_path, ToolResult(tool_call_id="c1", success=True, result=lines), hook)
    assert KEY not in result.result and "<redacted:OPENAI_API_KEY>" in result.result
    saved = [file for file in tmp_path.rglob("c1.txt")]
    assert saved and KEY not in saved[0].read_text()


async def test_a_company_names_more_variables_to_hide(tmp_path):
    policy = AgentPolicy(policy="secret_names: ['^DATA_DIR$']")
    result = ToolResult(tool_call_id="c1", success=True, result="ls /work/data-folder")
    assert (await shown(tmp_path, result, HarnessToolHook(policy=policy))).result == "ls <redacted:DATA_DIR>"


async def test_what_a_background_task_printed_reaches_the_model_without_keys(tmp_path):
    from max_ai.base.loop import LoopState
    from max_ai.base.sandbox import TaskState, TaskStatus
    from max_ai.core.harness.hook import HarnessLoopHook

    tool_ctx = context(tmp_path)
    ctx = tool_ctx.run_context
    ctx.tasks = {"1": "python3 serve.py"}
    ended = TaskState(id="1", command="python3 serve.py", started=0, state=TaskStatus.DONE, code=0,
                      output=f"using key {KEY}\nbye")
    (note,) = HarnessLoopHook(sandbox=tool_ctx.sandbox).bash_notes(ctx, LoopState(), {"1": ended})
    assert KEY not in note and "using key <redacted:OPENAI_API_KEY>\nbye" in note


async def test_a_key_with_a_quote_or_a_backslash_is_hidden_in_a_result_that_is_not_text(tmp_path):
    odd = 'pa"ss\\word\nline2'
    box_ctx = context(tmp_path, {"DB_PASSWORD": odd})
    record = ToolCallRecord(id="c1", tool_name="bash", parameters={"command": "x"})
    result = ToolResult(tool_call_id="c1", success=True, result={"password": odd, "text": f"it is {odd}"})
    shown_ = await HarnessToolHook().after(BashTool(), record, box_ctx, result)
    assert shown_.result == '{"password": "<redacted:DB_PASSWORD>", "text": "it is <redacted:DB_PASSWORD>"}'
