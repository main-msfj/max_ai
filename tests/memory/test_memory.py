"""Memory: facts kept on the host, an index made from them, three tools and what the prompt says."""

from pathlib import Path

import pytest

from max_ai.base.memory import Fact
from max_ai.capabilities.memory import LocalMemory
from max_ai.capabilities.tools.memory import DeleteMemoryTool, ReadMemoryTool, UpdateMemoryTool
from max_ai.core.tool import ToolDispatcher, ToolRegistry
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord
from max_ai.types.tools import ToolApprovalMode

PYTEST = "---\nname: prefers-pytest\ndescription: uses pytest, never unittest\ntype: feedback\n---\nAlways pytest.\n"
UV = Fact(name="prefers-uv", type="user", description="Installs with uv", content="Because it is fast.")


@pytest.fixture
def memory(tmp_path) -> LocalMemory:
    return LocalMemory(tmp_path)


@pytest.fixture
def folder(memory) -> Path:
    """Where the facts of ``user-1`` are; made as a user who edits by hand would."""
    made = Path(memory.path, "user-1")
    made.mkdir()
    return made


@pytest.fixture
def call(memory):
    """Call a memory tool as ``user-1``, with no sandbox. A call that waits
    for the user's approval is approved."""
    ctx = RunContext(user_id="user-1", session_id="s1")
    tools = ToolRegistry([ReadMemoryTool(memory), UpdateMemoryTool(memory), DeleteMemoryTool(memory)])
    dispatcher = ToolDispatcher(tools, None)

    async def run(tool, **parameters):
        record = ToolCallRecord(tool_name=tool, parameters=parameters)
        result = await dispatcher.dispatch(record, ctx)
        if result is None:
            record.approve()
            result = await dispatcher.dispatch(record, ctx)
        return result

    return run


# -------- THE INDEX ---------------------------------------------------------------
async def test_the_index_has_one_line_per_fact_in_order(memory, folder):
    assert await memory.index("nobody") == ""
    (folder / "prefers-pytest.md").write_text(PYTEST)
    (folder / "acme.md").write_text("---\ndescription: deploys on Fridays\n---\nx")
    (folder / "loose.md").write_text("no header at all")
    (folder / "notes.txt").write_text("not a fact")
    (folder / "my notes.md").write_text("its name cannot be a fact's")
    assert (await memory.index("user-1")).splitlines() == [
        "- acme: deploys on Fridays",
        "- loose: ",
        "- prefers-pytest (feedback): uses pytest, never unittest",
    ]


async def test_a_long_index_is_cut_and_says_so(memory, folder, monkeypatch):
    monkeypatch.setattr(LocalMemory, "MAX_ENTRIES", 2)
    monkeypatch.setattr(LocalMemory, "MAX_DESCRIPTION", 5)
    for name in ("a", "b", "c", "d"):
        (folder / f"{name}.md").write_text(f"---\ndescription: fact {name} in full\n---\nx")
    assert (await memory.index("user-1")).splitlines() == [
        "- a: fact ", "- b: fact ", "[2 more facts not listed]",
    ]


async def test_a_memory_that_cannot_be_read_gives_an_empty_index(memory):
    Path(memory.path, "user-1").write_text("a file where the folder goes")

    async def broken(user_id: str) -> list[Fact]:
        raise OSError("the disk is gone")

    assert await memory.index("user-1") == ""
    memory._list = broken  # type: ignore[method-assign]
    assert await memory.index("user-1") == "" and await memory.index("not/a/user") == ""


async def test_each_user_has_their_own_facts(memory):
    await memory.update("user-1", UV)
    assert await memory.index("user-2") == "" and await memory.read("user-2", "prefers-uv") is None
    assert await memory.index("user-1") == "- prefers-uv (user): Installs with uv"


# -------- THE STORE ---------------------------------------------------------------
async def test_a_fact_is_a_markdown_file_the_user_can_edit(memory, folder):
    await memory.update("user-1", UV)
    file = folder / "prefers-uv.md"
    assert file.read_text() == (
        "---\nname: prefers-uv\ndescription: Installs with uv\ntype: user\n---\nBecause it is fast.\n"
    )
    assert not list(folder.glob("*.tmp")) and file.stat().st_mode & 0o777 == 0o600
    # Edited by hand: the name is the file's, whatever its header says.
    file.write_text("---\nname: other\ndescription: uv only\ntype: habit\n---\nNew text.\n")
    assert await memory.read("user-1", "prefers-uv") == Fact(
        name="prefers-uv", type="habit", description="uv only", content="New text."
    )
    # A file without a header is all content.
    (folder / "loose.md").write_text("just a note")
    assert await memory.read("user-1", "loose") == Fact(name="loose", type="", description="", content="just a note")


async def test_a_fact_is_checked_before_it_is_saved(memory):
    for change, said in (
        ({"name": "../evil"}, "not the name of a fact"),
        ({"name": "a" * 65}, "not the name of a fact"),
        ({"type": " "}, "type is one word"),
        ({"type": "x" * 31}, "type is one word"),
        ({"description": "x" * 151}, "at most 150 characters"),
        ({"description": ""}, "at most 150 characters"),
        ({"content": "  "}, "cannot be empty"),
        ({"content": "x" * 4_001}, "split it into smaller facts"),
    ):
        with pytest.raises(ValueError, match=said):
            await memory.update("user-1", UV.model_copy(update=change))
    assert await memory.index("user-1") == ""
    # The type is the model's to choose, and what breaks a line is joined into one.
    free = UV.model_copy(update={"type": "team  habit", "description": "uv,\n never pip"})
    assert await memory.update("user-1", free) == Fact(
        name="prefers-uv", type="team habit", description="uv, never pip", content="Because it is fast."
    )


async def test_two_saves_of_one_fact_at_once_both_end_well(memory, folder, monkeypatch):
    import asyncio
    import os

    # Each save stops just before its file takes its place, so the two overlap.
    replace = os.replace
    drafts: list[str] = []

    def slow(draft: str, file: Path) -> None:
        drafts.append(Path(draft).name)
        replace(draft, file)

    monkeypatch.setattr(os, "replace", slow)
    newer = UV.model_copy(update={"content": "Newer."})
    await asyncio.gather(memory.update("user-1", UV), memory.update("user-1", newer))
    assert len(set(drafts)) == 2 and [path.name for path in folder.iterdir()] == ["prefers-uv.md"]
    kept = await memory.read("user-1", "prefers-uv")
    assert kept is not None and kept.content in ("Because it is fast.", "Newer.")
    # A write that fails leaves no draft behind.
    monkeypatch.setattr(os, "replace", lambda draft, file: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError):
        await memory.update("user-1", UV)
    assert [path.name for path in folder.iterdir()] == ["prefers-uv.md"]


async def test_a_fact_is_deleted_once(memory):
    await memory.update("user-1", UV)
    assert await memory.delete("user-1", "prefers-uv") is True
    assert await memory.delete("user-1", "prefers-uv") is False


# -------- THE TOOLS ---------------------------------------------------------------
async def test_the_tools_save_read_replace_and_delete_a_fact(call, folder):
    saved = await call("update_memory", **UV.model_dump())
    assert saved.success and saved.result == "Saved prefers-uv."
    read = await call("read_memory", name="prefers-uv")
    assert read.result == (folder / "prefers-uv.md").read_text()
    # The whole fact again, under the same name: it takes the place of the old one.
    await call("update_memory", **{**UV.model_dump(), "content": "Newer."})
    assert (await call("read_memory", name="prefers-uv")).result.endswith("---\nNewer.\n")
    assert [path.name for path in folder.iterdir()] == ["prefers-uv.md"]
    deleted = await call("delete_memory", name="prefers-uv")
    assert deleted.success and deleted.result == "Deleted prefers-uv." and not list(folder.iterdir())


async def test_the_tools_say_what_is_wrong_in_words_the_model_can_act_on(call):
    for tool in ("read_memory", "delete_memory"):
        missing = await call(tool, name="nothing")
        assert not missing.success and "There is no fact named 'nothing'" in missing.error
        odd = await call(tool, name="a/b")
        assert not odd.success and "not the name of a fact" in odd.error
    bad = await call("update_memory", **{**UV.model_dump(), "description": "x" * 151})
    assert not bad.success and bad.error == "Not saved: description is one line of at most 150 characters."
    short = await call("update_memory", name="only-a-name")
    assert not short.success


async def test_a_fact_that_could_not_be_read_back_whole_is_not_saved(memory):
    # A small model: its tool results are short, so its facts are too.
    ctx = RunContext(user_id="user-1", session_id="s1")
    tools = ToolRegistry([ReadMemoryTool(memory), UpdateMemoryTool(memory)])
    dispatcher = ToolDispatcher(tools, None)
    dispatcher.hook.max_result_chars = 300

    async def call(tool: str, **parameters: str) -> tuple[bool, str]:
        record = ToolCallRecord(tool_name=tool, parameters=parameters)
        result = await dispatcher.dispatch(record, ctx)
        assert result is not None
        return result.success, str(result.result or result.error)

    assert await call("update_memory", **{**UV.model_dump(), "content": "x" * 400}) == (
        False,
        "Not saved: the fact has 467 characters and only 300 can be read back whole. "
        "Make it shorter, or split it into smaller facts.",
    )
    assert await memory.index("user-1") == ""
    saved, _ = await call("update_memory", **{**UV.model_dump(), "content": "x" * 200})
    read, text = await call("read_memory", name="prefers-uv")
    assert saved and read and text.endswith("x" * 200 + "\n") and "not shown" not in text


def test_only_deleting_a_fact_asks_the_user(memory):
    read, update, delete = ReadMemoryTool(memory), UpdateMemoryTool(memory), DeleteMemoryTool(memory)
    assert read.read_only and not update.read_only and not read.sandbox
    assert read.approval_mode == update.approval_mode == ToolApprovalMode.AUTO_APPROVED
    assert delete.approval_mode == ToolApprovalMode.ASK_APPROVED
    assert list(update.parameters["properties"]) == ["name", "type", "description", "content"]


# -------- THE AGENT AND THE PROMPT ------------------------------------------------
def test_the_prompt_says_how_to_use_the_memory_and_lists_it(memory):
    block = memory.block("- a (user): x")
    assert "Call read_memory with the name of a fact" in block
    assert "call update_memory with these four fields" in block and "remove it with delete_memory" in block
    assert "at most 150 characters" in block and block.endswith("Memory:\n- a (user): x")
    assert memory.block("").endswith("Memory:\n(none yet)")


def test_an_agent_with_a_memory_gets_its_three_tools_and_needs_no_sandbox(memory):
    from max_ai.capabilities.stacks.builder import PromptBuilder
    from max_ai.capabilities.stacks.task_analysis_layer import TaskAnalysisLayer
    from max_ai.core.harness.rules import Harness

    Harness.combination_rules([], None, None, memory)
    names = {tool.name for tool in Harness.tool_combination([], None, None, memory)}
    assert {"read_memory", "update_memory", "delete_memory"} <= names and "write_file" not in names
    assert "read_memory" not in {tool.name for tool in Harness.tool_combination([], None, None)}
    # The reminder to save shows only when the agent has a memory.
    line = "write it to\n  your memory with update_memory first"
    assert line in PromptBuilder([TaskAnalysisLayer()]).build({"memory": "how to use it"})
    assert line not in PromptBuilder([TaskAnalysisLayer()]).build()


def test_a_memory_is_stored_as_its_folder_and_built_again(memory):
    again = LocalMemory.deserialize(memory.serialize().model_dump_json())
    assert isinstance(again, LocalMemory) and again.path == memory.path


async def test_an_agent_without_a_sandbox_saves_a_fact_and_the_next_session_sees_it(memory):
    from max_ai.core.messages import AssistantMessage, ToolCall
    from max_ai.types.completions import LLMResponse, Usage
    from tests.agents.test_new_agent import agent

    fact = {"name": "likes-tea", "type": "user", "description": "Likes tea", "content": "Green tea."}
    answers = [
        AssistantMessage(source="m", content="", tool_calls=[
            ToolCall(id="c1", tool_name="update_memory", parameters=fact)
        ]),
        AssistantMessage(source="m", content="Saved."),
        AssistantMessage(source="m", content="Hi."),
    ]
    prompts: list[str] = []

    async def model(messages, tools=None, output_format=None, **options):
        prompts.append(str(messages[0].content))
        message = answers.pop(0)
        reason = "tool_calls" if message.tool_calls else "stop"
        return LLMResponse(message=message, finish_reason=reason, usage=Usage(), model="m")

    made = agent(memory=memory)
    made.client.run = model
    # 1. The fact is saved on the host; the prompt of this session does not change.
    first = RunContext(user_id="u", session_id="s1")
    state = await made.run("I like tea", first)
    assert state.message is not None and state.message.text() == "Saved." and first.memory_index == ""
    assert Path(memory.path, "u", "likes-tea.md").read_text().endswith("---\nGreen tea.\n")
    assert "Memory:\n(none yet)" in prompts[0] and "Memory:\n(none yet)" in prompts[1]
    # 2. A new session opens with it in its index.
    later = RunContext(user_id="u", session_id="s2")
    await made.run("hello", later)
    assert later.memory_index == "- likes-tea (user): Likes tea" and later.memory_index in prompts[2]
    await made.close()
