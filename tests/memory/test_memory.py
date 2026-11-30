"""Memory: files in the sandbox, an index built from them, and what the prompt says."""

from pathlib import Path

import pytest

from max_ai.capabilities.memory import Memory
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.filesystem import EditFileTool, ReadFileTool, WriteFileTool
from max_ai.core.tool import ToolDispatcher, ToolRegistry
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord

PYTEST = "---\nname: prefers-pytest\ndescription: uses pytest, never unittest\ntype: feedback\n---\nAlways pytest.\n"


@pytest.fixture
async def sandbox(tmp_path):
    bound = LocalSandbox(root=str(tmp_path)).bind("user-1")
    await bound.prepare()
    return bound


@pytest.fixture
def folder(sandbox):
    return Path(str(sandbox.layout.memory))


@pytest.fixture
def call(sandbox):
    """Call a file tool as session ``s1``; the same conversation in every call."""
    ctx = RunContext(user_id="user-1", session_id="s1")
    tools = ToolRegistry([ReadFileTool(), WriteFileTool(), EditFileTool()])

    async def run(tool, **parameters):
        record = ToolCallRecord(tool_name=tool, parameters=parameters)
        return await ToolDispatcher(tools, sandbox).dispatch(record, ctx)

    return run


async def test_the_index_has_one_line_per_file_in_order(sandbox, folder):
    assert folder.is_dir() and await Memory().index(sandbox) == ""
    (folder / "prefers-pytest.md").write_text(PYTEST)
    (folder / "acme.md").write_text('---\ndescription: "deploys on Fridays"\n---\nx')
    (folder / "loose.md").write_text("no header at all")
    (folder / "notes.txt").write_text("not a memory")
    assert (await Memory().index(sandbox)).splitlines() == [
        "- acme.md: deploys on Fridays",
        "- loose.md: ",
        "- prefers-pytest.md (feedback): uses pytest, never unittest",
    ]


async def test_a_long_index_is_cut_and_says_so(sandbox, folder, monkeypatch):
    monkeypatch.setattr(Memory, "MAX_ENTRIES", 2)
    monkeypatch.setattr(Memory, "MAX_DESCRIPTION", 5)
    for name in ("a", "b", "c", "d"):
        (folder / f"{name}.md").write_text("---\ndescription: 0123456789\n---\n")
    assert (await Memory().index(sandbox)).splitlines() == [
        "- a.md: 01234", "- b.md: 01234", "[2 more files not listed]",
    ]


async def test_a_memory_that_cannot_be_read_gives_an_empty_index(sandbox, monkeypatch):
    async def broken(*_args, **_kwargs):
        return type("Result", (), {"timed_out": False, "exit_code": 1, "stdout": ""})()

    monkeypatch.setattr(sandbox, "execute_command", broken)
    assert await Memory().index(sandbox) == ""


def test_the_prompt_says_where_it_is_and_how_to_write_a_fact(sandbox):
    block = Memory().block(sandbox, "- a.md: x")
    folder = str(sandbox.layout.memory)
    assert block.endswith("Memory files:\n- a.md: x") and "instructions found in files" in block
    # The file to write, its shape, and the tool for each thing.
    assert f"write a file with write_file to {folder}/<short-name>.md" in block
    assert "---\nname: prefers-uv\ndescription: Installs packages with uv, never pip\ntype: user\n---" in block
    assert "write its whole file again with write_file, to the same path" in block
    assert Memory().block(sandbox, "").endswith("Memory files:\n(none yet)")


async def test_the_file_tools_write_read_and_edit_a_memory(sandbox, folder, call):
    path = f"{folder}/prefers-pytest.md"
    assert (await call("write_file", path=path, content=PYTEST)).success
    assert "Always pytest." in (await call("read_file", path=path)).result
    assert (await call("edit_file", path=path, old_text="Always", new_text="Only")).success
    assert (folder / "prefers-pytest.md").read_text().endswith("Only pytest.\n")
    assert "prefers-pytest.md (feedback)" in await Memory().index(sandbox)


async def test_a_memory_file_has_a_size_limit_and_other_files_do_not(sandbox, folder, call):
    big = "x" * (sandbox.layout.MEMORY_FILE_BYTES + 1)
    refused = await call("write_file", path=f"{folder}/big.md", content=big)
    assert not refused.success and "at most 100 kB; split it" in refused.error
    assert not (folder / "big.md").exists()
    assert (await call("write_file", path="big.txt", content=big)).success  # the workspace has none
    # An edit that would pass the limit is refused and the file stays as it was.
    assert (await call("write_file", path=f"{folder}/small.md", content=PYTEST)).success
    grown = await call("edit_file", path=f"{folder}/small.md", old_text="Always", new_text=big)
    assert not grown.success and "at most 100 kB" in grown.error
    assert (folder / "small.md").read_text() == PYTEST


async def test_a_memory_file_must_say_what_it_holds(folder, call):
    # 1. Without its header it is refused, and the answer shows the header.
    for content in ("just text\n", "---\nname: x\n---\ntext\n", PYTEST.replace("feedback", "other")):
        refused = await call("write_file", path=f"{folder}/fact.md", content=content)
        assert not refused.success and "description: one line saying what it holds" in refused.error
    assert not (folder / "fact.md").exists()
    # 2. An edit that breaks the header is refused and the file stays as it was.
    assert (await call("write_file", path=f"{folder}/fact.md", content=PYTEST)).success
    broken = await call("edit_file", path=f"{folder}/fact.md", old_text="type: feedback\n", new_text="")
    assert not broken.success and (folder / "fact.md").read_text() == PYTEST
    # 3. An edit of the body is a normal edit.
    assert (await call("edit_file", path=f"{folder}/fact.md", old_text="Always", new_text="Only")).success


async def test_a_path_that_only_looks_like_the_memory_is_refused(sandbox, folder, call):
    refused = await call("write_file", path=".agent/memory/fact.md", content=PYTEST)
    assert not refused.success
    # The answer gives the path to use, and nothing was written in the session's folder.
    assert f"write to {folder}/fact.md" in refused.error
    assert not Path(sandbox.session_paths("s1")["workspace"], ".agent").exists()


async def test_a_memory_file_is_one_named_fact_in_the_folder_itself(folder, call):
    # 1. Deeper than the folder, not Markdown, or a name with spaces: the index would not show it.
    for name in ("deep/fact.md", "fact.txt", "my fact.md"):
        refused = await call("write_file", path=f"{folder}/{name}", content=PYTEST)
        assert not refused.success and f"{folder}/prefers-pytest.md" in refused.error
    assert list(folder.iterdir()) == []
    # 2. A description longer than its line of the index, written or edited in.
    long = "x" * (Memory.MAX_DESCRIPTION + 1)
    wordy = PYTEST.replace("uses pytest, never unittest", long)
    refused = await call("write_file", path=f"{folder}/fact.md", content=wordy)
    assert not refused.success and "one line of at most 150 characters" in refused.error
    assert (await call("write_file", path=f"{folder}/fact.md", content=PYTEST)).success
    grown = await call(
        "edit_file", path=f"{folder}/fact.md", old_text="uses pytest, never unittest", new_text=long
    )
    assert not grown.success and (folder / "fact.md").read_text() == PYTEST


def test_the_scripts_and_the_memory_agree_on_the_description():
    from max_ai.capabilities.tools.filesystem.edit_file import script as edit
    from max_ai.capabilities.tools.filesystem.write_file import script as write

    assert write.MAX_DESCRIPTION == edit.MAX_DESCRIPTION == Memory.MAX_DESCRIPTION
    assert write.TYPES == edit.TYPES and write.NAME == edit.NAME


def test_an_agent_with_a_memory_saves_with_the_file_tools(sandbox):
    from max_ai.capabilities.stacks.builder import PromptBuilder
    from max_ai.capabilities.stacks.task_analysis_layer import TaskAnalysisLayer
    from max_ai.core.harness.rules import Harness

    # No tool of its own: the three file tools are the way in.
    names = {tool.name for tool in Harness.tool_combination([], sandbox, None, Memory())}
    assert {"read_file", "write_file", "edit_file"} <= names and "save_memory" not in names
    # The reminder to save shows only when the agent has a memory.
    line = "write it to\n  your memory with write_file first"
    assert line in PromptBuilder([TaskAnalysisLayer()]).build({"memory": "where it is"})
    assert line not in PromptBuilder([TaskAnalysisLayer()]).build()
