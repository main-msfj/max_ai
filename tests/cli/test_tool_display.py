"""How a tool call is shown to a person: its name and the lines it changes."""

from max_ai.core.tool.display import changes, tool_label
from max_ai.interface.cli.blocks import ToolBlock

EDIT = {
    "path": "config.py",
    "old_text": "limit: int = Field(\n    default=50,\n    ge=1,",
    "new_text": "limit: int = Field(\n    default=80,\n    ge=1,",
}


def test_an_edit_gives_the_lines_that_leave_and_enter_with_the_ones_that_stay():
    assert changes("edit_file", EDIT) == [
        (" ", "limit: int = Field("), ("-", "    default=50,"), ("+", "    default=80,"), (" ", "    ge=1,"),
    ]


def test_a_written_file_is_all_new_lines_and_other_tools_change_nothing():
    assert changes("write_file", {"path": "a.md", "content": "one\ntwo"}) == [("+", "one"), ("+", "two")]
    assert changes("bash", {"command": "ls"}) == []
    assert changes("edit_file", {"path": "a.md"}) == []


def test_a_tool_is_named_as_a_person_reads_it():
    assert [tool_label(name) for name in ("edit_file", "write_file", "bash", "weather")] == [
        "Edit", "Write", "Bash", "weather",
    ]


def test_the_block_of_an_edit_counts_its_lines_and_shows_them():
    block = ToolBlock("edit_file", EDIT)
    assert block._title().plain.endswith("Edit  config.py  +1 −1")
    assert block._input().plain.splitlines() == [
        "IN     limit: int = Field(", "     −     default=50,", "     +     default=80,", "           ge=1,",
    ]


def test_a_long_change_is_cut_until_the_block_is_opened():
    content = "\n".join(f"line {n}" for n in range(20))
    block = ToolBlock("write_file", {"path": "a.md", "content": content})
    folded = block._input().plain.splitlines()
    assert len(folded) == ToolBlock.DIFF_LINES + 1 and folded[-1] == "     … +16 lines · click to open"
    assert block._title().plain.endswith("Write  a.md  +20")
    block.add_class("-expanded")
    assert len(block._input().plain.splitlines()) == 20


def test_a_folded_change_starts_just_before_the_first_line_that_changes():
    same = "\n".join(f"same {n}" for n in range(10))
    edit = {"path": "a.py", "old_text": f"{same}\nold", "new_text": f"{same}\nnew"}
    assert ToolBlock("edit_file", edit)._input().plain.splitlines() == [
        "IN     same 9", "     − old", "     + new", "     … +9 lines · click to open",
    ]


def test_the_lines_are_numbered_once_the_tool_says_where_the_change_begins():
    from max_ai.types.tool_call import ToolResult

    block = ToolBlock("edit_file", EDIT)
    block.result = ToolResult.success_result("c1", "Edited", metadata={"line": 38})
    assert block._input().plain.splitlines() == [
        "IN     38   limit: int = Field(", "       39 −     default=50,",
        "       39 +     default=80,", "       40       ge=1,",
    ]
    # A written file starts at its first line, known before it runs.
    written = ToolBlock("write_file", {"path": "a.md", "content": "one\ntwo"})
    assert written._input().plain.splitlines() == ["IN      1 + one", "        2 + two"]


def test_a_command_and_what_it_printed_show_a_few_lines_until_opened():
    from max_ai.types.tool_call import ToolResult

    script = "python3 - <<'EOF'\n" + "\n".join(f"step_{n}()" for n in range(8)) + "\nEOF"
    block = ToolBlock("bash", {"command": script, "description": "Run the steps"})
    assert block._out().plain == "OUT  running…"  # the key is offered on a line of the transcript
    block.result = ToolResult.success_result("c1", "exit code: 3\n" + "\n".join(f"out {n}" for n in range(9)))
    block._output = "\n".join(f"out {n}" for n in range(9))
    assert block._input().plain.splitlines() == [
        "IN   python3 - <<'EOF'", "     step_0()", "     step_1()", "     … +7 lines · click to open",
    ]
    assert block._out().plain.splitlines() == [
        "OUT  out 0", "     out 1", "     out 2", "     … +6 lines · click to open",
    ]
    # How it went is at the end of the title, not in a line of its own.
    assert block._title().plain.startswith("● Bash  Run the steps  exit 3")
    block.add_class("-expanded")
    assert len(block._input().plain.splitlines()) == 10 and len(block._out().plain.splitlines()) == 9


def test_a_failure_is_one_line_and_a_read_file_only_counts_its_lines():
    from max_ai.types.tool_call import ToolResult

    failed = ToolBlock("edit_file", EDIT)
    failed.complete(ToolResult.execution_error("c1", "a.py: it resolves outside\nmore detail"))
    assert failed._out().plain.splitlines() == [
        "OUT  Error: a.py: it resolves outside", "     … +1 line · click to open",
    ]
    read = ToolBlock("read_file", {"path": "a.py"})
    read.complete(ToolResult.success_result("c2", "one\ntwo\nthree"))
    assert read._out().plain == "OUT  3 lines · click to open"


def test_the_card_of_a_call_that_asks_shows_what_goes_in_and_why():
    command = "if [ -e .env ]; then printf 'a; b\\n'; cat .env; fi && ls"
    card = ToolBlock.approval("bash", {"command": command, "description": "Read the keys"}, "it names a file of keys")
    assert card.plain.splitlines() == [
        "● Bash  Read the keys", "",
        "  IN   if [ -e .env ];", "       then printf 'a; b\\n';", "       cat .env;", "       fi && ls", "",
        "  WHY  it names a file of keys",
    ]
    # A file tool shows its lines; without a reason there is no WHY.
    edit = ToolBlock.approval("edit_file", EDIT, None)
    assert "−     default=50," in edit.plain and "WHY" not in edit.plain


def test_a_command_is_cut_in_lines_only_outside_quotes_and_a_script_is_left_as_it_is():
    from max_ai.core.tool.display import command_lines

    assert command_lines("cd app && echo 'a; b' || exit 1; ls") == ["cd app && echo 'a; b' || exit 1;", "ls"]
    script = "python3 - <<'PY'\nfor n in range(2):\n    print(n); print('x')\nPY"
    assert command_lines(script) == script.splitlines()


def test_the_workspace_is_listed_where_it_is_and_drawn_as_a_tree(tmp_path):
    import subprocess

    from max_ai.interface.cli.widgets import WorkspaceTree

    (tmp_path / "output" / "sheets").mkdir(parents=True)
    (tmp_path / "output" / "sheets" / "flights.xlsx").touch()
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").touch()
    (tmp_path / "index.html").touch()
    printed = subprocess.run(
        WorkspaceTree.command(str(tmp_path)), shell=True, capture_output=True, text=True, check=True
    ).stdout
    assert WorkspaceTree.read(printed) == [
        ("output", True), ("index.html", False), ("output/sheets", True),
        ("output/sheets/flights.xlsx", False),
    ]


def test_the_theme_is_the_one_tried_then_the_saved_one_then_gray(tmp_path, monkeypatch):
    from max_ai.config import setting
    from max_ai.interface.cli.theme import Theme

    monkeypatch.setattr(setting, "max_ai_home", tmp_path)
    monkeypatch.delenv(Theme.ENV, raising=False)
    assert Theme.chosen() == "gray"
    Theme.save("blue")
    assert Theme.chosen() == "blue" and (tmp_path / "cli.json").read_text() == '{\n  "theme": "blue"\n}\n'
    monkeypatch.setenv(Theme.ENV, "teal")
    assert Theme.chosen() == "teal"
    # A name that is no theme, or a file that cannot be read, is gray.
    monkeypatch.setenv(Theme.ENV, "pink")
    assert Theme.chosen() == "gray"
    monkeypatch.delenv(Theme.ENV)
    (tmp_path / "cli.json").write_text("not json")
    assert Theme.chosen() == "gray"
    import pytest

    with pytest.raises(ValueError, match="pink is not a theme"):
        Theme.save("pink")


def test_a_compaction_whose_summary_failed_says_what_was_lost():
    from max_ai.core.event_type import CompactionEvent
    from max_ai.interface.cli.blocks import CompactionBlock

    def header(**given) -> str:
        block = CompactionBlock("SummaryCompaction")
        block.done = True
        block.event = CompactionEvent(
            source="loop", strategy="SummaryCompaction", changed=True, kept_message_count=6,
            tokens_before=90_000, tokens_after=12_000, **given,
        )
        return block._header().plain

    assert "failed" not in header(summary="Goal: build fizz", removed=14)
    assert "the summary failed: 14 messages left without one" in header(removed=14, summary_failed=True)


def test_a_background_command_and_the_task_tools_say_what_they_do():
    from max_ai.core.tool.display import tool_summary

    command = {"command": "pytest -q", "description": "Run the tests"}
    assert tool_summary("bash", {**command, "background": True}) == "in background · Run the tests"
    assert tool_summary("bash", {**command, "background": False}) == "Run the tests"
    assert tool_summary("task_output", {"task_id": "2"}) == "task 2"
    assert tool_summary("task_output", {}) == "all tasks"
    assert [tool_label(name) for name in ("task_output", "stop_task")] == ["Task output", "Stop task"]


async def test_a_tool_is_its_title_alone_until_verbose_and_the_lines_of_a_turn_are_short(tmp_path):
    from max_ai.capabilities.tools.bash import BashTool
    from max_ai.core.event_type import (
        ReasoningIterationEvent,
        ToolAutoApprovalEvent,
        ToolCallEvent,
        ToolCallResponseEvent,
    )
    from max_ai.interface.cli.blocks import NoteLine
    from max_ai.types.tool_call import ToolCallRecord, ToolResult
    from tests.cli.test_textual_interaction import make_app

    (tmp_path / "work").mkdir()
    app = make_app(tmp_path, [BashTool()])
    call = {"command": "ls src", "description": "List the sources"}

    def lines() -> list[str]:
        return [str(line.render()) for line in app.query(NoteLine)]

    async with app.run_test() as pilot:
        await app.agent.sandbox.bind(app.user_id).prepare()
        # 1. Not verbose: the block is its title; what went in and came out is hidden.
        await app._write_event(ToolCallEvent(source="t", tool_call_id="c1", tool_name="bash", parameters=call))
        await app._write_event(ToolCallResponseEvent(
            source="t", tool_call_id="c1", tool_result=ToolResult.success_result("c1", "a.py\nb.py"),
        ))
        await pilot.pause(0.2)
        block = app.query_one(ToolBlock)
        card = block.query_one(".card")
        assert "Bash  List the sources" in block._title().plain and not card.display
        # A click still opens it.
        block.on_click()
        await pilot.pause(0.1)
        assert card.display
        block.on_click()
        # 2. Verbose: every block shows its card, and going back hides it again.
        await app.action_toggle_verbose()
        await pilot.pause(0.1)
        assert card.display
        # 3. In verbose the approval is one line; the iteration is never a line of its own.
        await app._write_event(ToolAutoApprovalEvent(source="t", tool_call_id="c2", tool_name="stop_task"))
        await app._write_event(ReasoningIterationEvent(source="t", iteration=2, max_iterations=50))
        await pilot.pause(0.1)
        assert "● stop_task · auto-approved" in lines() and not any("iteration" in line for line in lines())
        # Done counts the model calls, and in verbose says their limit.
        await app._write_turn_summary({
            "event_type": "done", "finish_reason": "stop", "text": "", "usage": {},
            "model_calls": 2, "compactions": 0, "by_harness": False,
        })
        await pilot.pause(0.1)
        assert any("· 2 model calls of 50" in line for line in lines())
        # 4. A rule that is kept is said short: the rule itself is not shown.
        again = ToolCallRecord(id="c4", tool_name="bash", parameters=call)
        app.context.tool_state.add(again)
        kept: list[str] = []
        app.server._go_on = lambda talk: None  # only the approval is tried: no turn goes on
        await app._apply_approval(again, 1, kept)
        await pilot.pause(0.1)
        assert "○ bash: always allowed · change it in /settings" in lines()
        assert kept == ["bash(ls:*)"] and not any("bash(ls" in line for line in lines())
        await app.action_toggle_verbose()
        await pilot.pause(0.1)
        assert not card.display


async def test_the_key_that_sends_to_the_background_is_on_the_approval_line_while_it_runs(tmp_path):
    from max_ai.capabilities.tools.bash import BashTool
    from max_ai.core.event_type import ToolApprovalEvent, ToolCallEvent, ToolCallResponseEvent
    from max_ai.interface.cli.blocks import NoteLine
    from max_ai.types.tool_call import ToolCallRecord, ToolResult
    from tests.cli.test_textual_interaction import make_app

    (tmp_path / "work").mkdir()
    app = make_app(tmp_path, [BashTool()])
    call = {"command": "python3 for_loop.py", "description": "Run the script"}

    def lines() -> list[str]:
        return [str(line.render()) for line in app.query(NoteLine)]

    async with app.run_test() as pilot:
        # 1. It asks, the user approves once, and it runs: the key is on that same line.
        started = ToolCallEvent(source="t", tool_call_id="c1", tool_name="bash", parameters=call)
        await app._write_event(started)
        await app._write_event(ToolApprovalEvent(
            source="t", tool_call_id="c1", tool_name="bash", parameters=call, reason_for_approval="d"))
        record = ToolCallRecord(id="c1", tool_name="bash", parameters=call)
        app.context.tool_state.add(record)
        app.server._go_on = lambda talk: None  # only the approval is tried: no turn goes on
        await app._apply_approval(record, 0, [])
        assert "○ bash: approved once" in lines()
        await app._write_event(started)
        await pilot.pause(0.1)
        assert "○ bash: approved once |  send to background  ctrl+g" in lines()
        # 2. It ends by itself: the key is no longer offered.
        await app._write_event(ToolCallResponseEvent(
            source="t", tool_call_id="c1", tool_result=ToolResult.success_result("c1", "done")))
        await pilot.pause(0.1)
        assert "○ bash: approved once" in lines() and not any("send to" in line for line in lines())
        # 3. A resumed conversation: approved before its block is drawn, the key is offered too.
        resumed = ToolCallRecord(id="c2", tool_name="bash", parameters=call)
        app.context.tool_state.add(resumed)
        await app._apply_approval(resumed, 0, [])
        await app._write_event(ToolCallEvent(source="t", tool_call_id="c2", tool_name="bash", parameters=call))
        await pilot.pause(0.1)
        assert lines().count("○ bash: approved once |  send to background  ctrl+g") == 1
        # 4. A call that may still ask shows no key at its first event.
        await app._write_event(ToolCallEvent(source="t", tool_call_id="c3", tool_name="bash", parameters=call))
        await pilot.pause(0.1)
        assert sum("send to" in line for line in lines()) == 1
        # 5. Esc stops the turn: no line goes on offering a key that does nothing.
        await app._draw_interrupted()
        await pilot.pause(0.1)
        assert not any("send to" in line for line in lines())
        assert "○ bash: approved once" in lines() and app._approved == {} and app._own_lines == set()


def test_a_changed_line_is_tinted_to_the_width_it_is_given():
    shown = ToolBlock.diff([("-", "old"), ("+", "new"), (" ", "same")], 1, width=20)
    lines = shown.plain.splitlines()
    assert [len(line) for line in lines[:2]] == [20, 20]
    assert lines[2].rstrip() == lines[2]  # an unchanged line is not painted
    painted = [span for span in shown.spans if "on #" in str(span.style)]
    assert len(painted) == 2


def test_an_opened_change_keeps_its_long_lines_whole():
    long = "x" * 40
    cut = ToolBlock.diff([("+", long)], None, width=20).plain
    whole = ToolBlock.diff([("+", long)], None, width=20, clip=False).plain
    assert cut.endswith("…") and len(cut) == 20
    assert whole == f"+ {long}"


def test_a_tab_in_a_changed_line_counts_toward_its_width():
    shown = ToolBlock.diff([("+", "\tABCDEFGHIJKLMNOPQRSTUVWXYZ")], 5, width=20).plain
    assert "\t" not in shown and shown.endswith("…") and len(shown) == 20
