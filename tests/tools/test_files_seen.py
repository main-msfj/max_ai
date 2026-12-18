"""The file tools remember what the model saw and start where bash ended."""

from pathlib import Path

import pytest

from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.filesystem import EditFileTool, ReadFileTool, WriteFileTool
from max_ai.core.tool import ToolDispatcher, ToolRegistry
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord


@pytest.fixture
async def sandbox(tmp_path):
    bound = LocalSandbox(root=str(tmp_path)).bind("user-1")
    await bound.prepare()
    await bound.upload_file("s1", "notes.md", b"first\n")
    await bound.upload_file("s1", "repo/src/app.py", b"print(1)\n")
    return bound


@pytest.fixture
def ctx():
    return RunContext(user_id="user-1", session_id="s1")


@pytest.fixture
def workspace(sandbox):
    return Path(sandbox.session_paths("s1")["workspace"])


async def call(sandbox, ctx, tool_name, **parameters):
    registry = ToolRegistry([ReadFileTool(), WriteFileTool(), EditFileTool()])
    record = ToolCallRecord(tool_name=tool_name, parameters=parameters)
    return await ToolDispatcher(registry, sandbox).dispatch(record, ctx)


async def test_reading_notes_the_file_under_its_whole_path(sandbox, ctx, workspace):
    await call(sandbox, ctx, "read_file", path="./repo/../notes.md", limit=1)
    assert list(ctx.files_seen) == [f"{workspace}/notes.md"]


async def test_a_file_changed_by_someone_else_must_be_read_again(sandbox, ctx, workspace):
    await call(sandbox, ctx, "read_file", path="notes.md")
    (workspace / "notes.md").write_text("changed by a command\n")  # bash, or the user
    refused = await call(sandbox, ctx, "write_file", path="notes.md", content="mine\n")
    assert not refused.success and "it changed since you read it; read it again" in refused.error
    assert (workspace / "notes.md").read_text() == "changed by a command\n"
    await call(sandbox, ctx, "read_file", path="notes.md")
    assert (await call(sandbox, ctx, "write_file", path="notes.md", content="mine\n")).success


async def test_what_the_model_wrote_or_edited_counts_as_seen(sandbox, ctx, workspace):
    assert (await call(sandbox, ctx, "write_file", path="new.txt", content="one\n")).success
    assert (await call(sandbox, ctx, "write_file", path="new.txt", content="two\n")).success
    assert (await call(sandbox, ctx, "edit_file", path="new.txt", old_text="two", new_text="three")).success
    assert (await call(sandbox, ctx, "write_file", path="new.txt", content="four\n")).success
    assert (workspace / "new.txt").read_text() == "four\n"


async def test_an_edit_does_not_need_a_read_but_notes_the_file(sandbox, ctx, workspace):
    assert (await call(sandbox, ctx, "edit_file", path="notes.md", old_text="first", new_text="second")).success
    assert (await call(sandbox, ctx, "write_file", path="notes.md", content="third\n")).success


async def test_relative_paths_start_where_bash_ended(sandbox, ctx, workspace):
    ctx.cwd = f"{workspace}/repo"
    assert (await call(sandbox, ctx, "read_file", path="src/app.py")).result.endswith("print(1)")
    assert (await call(sandbox, ctx, "write_file", path="src/new.py", content="x = 1\n")).success
    assert (await call(sandbox, ctx, "edit_file", path="src/app.py", old_text="1", new_text="2")).success
    assert (workspace / "repo/src/new.py").exists()
    assert (workspace / "repo/src/app.py").read_text() == "print(2)\n"
    assert f"{workspace}/repo/src/app.py" in ctx.files_seen


async def test_from_a_skill_folder_a_relative_path_is_written_in_the_workspace(sandbox):
    ctx = RunContext(user_id="user-1", session_id="s1", cwd=str(sandbox.layout.skills))
    tools = ToolDispatcher(ToolRegistry([WriteFileTool(), EditFileTool()]), sandbox)
    workspace = Path(sandbox.session_paths("s1")["workspace"])
    write = ToolCallRecord(tool_name="write_file", parameters={"path": "fresh.md", "content": "one\n"})
    assert (await tools.dispatch(write, ctx)).success
    edit = ToolCallRecord(
        tool_name="edit_file", parameters={"path": "fresh.md", "old_text": "one", "new_text": "two"}
    )
    assert (await tools.dispatch(edit, ctx)).success
    assert (workspace / "fresh.md").read_text() == "two\n"
    assert not Path(str(sandbox.layout.skills), "fresh.md").exists()


async def test_a_path_outside_says_where_it_resolved_and_where_to_write(sandbox):
    ctx = RunContext(user_id="user-1", session_id="s1")
    path = f"{sandbox.layout.skills}/notes.md"
    record = ToolCallRecord(tool_name="write_file", parameters={"path": path, "content": "x"})
    result = await ToolDispatcher(ToolRegistry([WriteFileTool()]), sandbox).dispatch(record, ctx)
    workspace = sandbox.session_paths("s1")["workspace"]
    assert not result.success and f"resolves to {path}" in result.error
    assert workspace in result.error and "use a full path inside one of them" in result.error


async def test_a_long_file_is_written_in_parts_as_write_file_says(sandbox, ctx, workspace):
    assert (await call(sandbox, ctx, "write_file", path="long.txt", content="one\ntwo\n")).success
    for last, part in (("two\n", "three\n"), ("three\n", "four\n")):
        added = await call(sandbox, ctx, "edit_file", path="long.txt", old_text=last, new_text=last + part)
        assert added.success
    assert (workspace / "long.txt").read_text() == "one\ntwo\nthree\nfour\n"
