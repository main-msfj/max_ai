"""Real key/button interactions with the Textual CLI."""

import asyncio
import os

import pytest
from textual.widgets import Static, TextArea

from max_ai.agents import Agent
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.ask_user import AskUserTool
from max_ai.core.event_type import (
    ModelResponseEvent,
    ModelRetryEvent,
)
from max_ai.core.harness import messages as harness
from max_ai.core.messages import AssistantMessage, ToolCall, UserMessage
from max_ai.interface.cli.app import HelpScreen, MaxAIApp, read_inside
from max_ai.interface.cli.panel import PanelScreen
from max_ai.interface.cli.widgets import InfoPanel
from max_ai.interface.server import Talk
from max_ai.types.completions import Usage
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord
from tests.cli.test_sessions import EchoLLM


async def _resolve(app, ctx):
    """The calls of ``ctx`` wait for the user: the app asks them. Only the
    asking is tried: the server starts no turn when the last one is answered."""
    app.talk = Talk(ctx)
    app.context = ctx
    app.server._go_on = lambda talk: None
    return await app._resolve_requests()


def make_app(tmp_path, tools=()):
    agent = Agent("test", "d", "i", EchoLLM(), toolset=list(tools), sandbox=LocalSandbox(str(tmp_path / "work")))
    return MaxAIApp(agent)


@pytest.mark.asyncio
async def test_enter_submits_and_busy_draft_is_preserved(tmp_path):
    app = make_app(tmp_path)
    tasks = []
    app.server.send = lambda talk, text: tasks.append(text)
    async with app.run_test() as pilot:
        prompt = app.query_one(TextArea)
        prompt.text = "hello"
        await pilot.press("enter")
        assert tasks == ["hello"]
        prompt.text = "draft"
        await pilot.press("enter")
        assert prompt.text == "draft"
        await pilot.press("shift+enter")
        assert "\n" in prompt.text


@pytest.mark.asyncio
async def test_enter_during_a_model_turn_sends_to_the_inbox(tmp_path):
    app = make_app(tmp_path)
    async with app.run_test() as pilot:
        app._busy, app.talk.job = True, asyncio.get_running_loop().create_future()
        prompt = app.query_one(TextArea)
        prompt.text = "also this"
        await pilot.press("enter")
        assert app.context.inbox == ["also this"] and prompt.text == ""


@pytest.mark.asyncio
async def test_a_command_during_a_turn_opens_its_window_and_the_turn_stays_busy(tmp_path):
    app = make_app(tmp_path)
    async with app.run_test() as pilot:
        app._busy = app._in_turn = True
        app.talk.job = asyncio.get_running_loop().create_future()
        prompt = app.query_one(TextArea)
        # 1. A window opens over the turn; closed, the turn is still the one running.
        prompt.text = "/tools"
        await pilot.press("enter")
        await pilot.pause(0.5)
        assert isinstance(app.screen, PanelScreen) and prompt.text == "" and not app._free.is_set()
        await pilot.press("escape")
        await pilot.pause(0.3)
        assert not isinstance(app.screen, PanelScreen) and app._busy and app._free.is_set()
        # A turn that ended while the window was open leaves the prompt free.
        prompt.text = "/tools"
        await pilot.press("enter")
        await pilot.pause(0.5)
        app._in_turn = False
        await pilot.press("escape")
        await pilot.pause(0.3)
        assert not app._busy
        app._busy = app._in_turn = True
        # 2. What would start another turn or leave the conversation waits for its end.
        session = app.context.session_id
        for command in ("/new", "/resume", "!ls"):
            prompt.text = command
            await pilot.press("enter")
            await pilot.pause()
        assert app.context.session_id == session and app.context.inbox == []
        assert sum("A turn is running" in note for note in _notes(app)) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["yes", "no"])
async def test_approval_enter_while_busy(tmp_path, answer):
    app = make_app(tmp_path)
    ctx = RunContext()
    record = ToolCallRecord(id="a", tool_name="send_email", parameters={})
    ctx.tool_state.add(record)
    response = ctx
    async with app.run_test() as pilot:
        app._busy = True
        worker = asyncio.create_task(_resolve(app, response))
        await pilot.pause()
        app.query_one(TextArea).text = answer
        await pilot.press("enter")
        await asyncio.wait_for(worker, 2)
        assert not record.is_pending_approval


@pytest.mark.asyncio
async def test_always_allow_keeps_the_rule_in_the_users_permissions(tmp_path):
    from max_ai.capabilities.tools.bash import BashTool

    app = make_app(tmp_path, [BashTool()])
    ctx = RunContext(user_id="u")
    records = [ToolCallRecord(id=i, tool_name="bash", parameters={"command": c, "description": "d"})
               for i, c in (("a", "ls src"), ("b", "ls tests"), ("c", "python3 app.py"))]
    for record in records:
        ctx.tool_state.add(record)
    first, second, other = records

    async with app.run_test() as pilot:
        app._busy = True
        worker = asyncio.create_task(_resolve(app, ctx))
        await pilot.pause()
        await pilot.press("2")  # Yes, always allow bash(ls:*)
        for _ in range(40):  # the rule is kept first
            await pilot.pause(0.05)
            if other.is_pending_approval and not second.is_pending_approval:
                break
        # The next ls is covered by the prefix; code the model wrote still asks, with no "always".
        assert not first.is_pending_approval and not second.is_pending_approval
        assert not worker.done() and other.is_pending_approval
        await pilot.press("2")  # No, deny
        await asyncio.wait_for(worker, 2)
        assert not other.is_pending_approval and other.status.value != "approved"
    assert app.agent.policy.permission.allow == ["bash(ls:*)"]
    # Saved for the next start of the CLI.
    assert MaxAIApp.permissions_file(app.agent.name, app.user_id).read_text() == "allow:\n- bash(ls:*)\n"


def _ask(text: str, options: list[str]) -> dict:
    return {"questions": [{"question": text, "options": [{"label": o} for o in options]}]}


@pytest.mark.asyncio
async def test_question_button_and_token_events(tmp_path):
    app = make_app(tmp_path)
    ctx = RunContext()
    record = ToolCallRecord(id="q", tool_name=AskUserTool.TOOL_NAME, parameters=_ask("Format?", ["CSV", "JSON"]))
    record.await_user_input()
    ctx.tool_state.add(record)
    response = ctx
    async with app.run_test(size=(120, 45)) as pilot:
        app._busy = True
        worker = asyncio.create_task(_resolve(app, response))
        await pilot.pause()
        await pilot.press("enter")  # question form: enter picks the highlighted option
        await asyncio.wait_for(worker, 2)
        assert record.result.result == {"answers": {"Format?": "CSV"}}
        for _ in range(2):
            await app._write_event(ModelResponseEvent(source="test", response="", usage=Usage(tokens_input=10, tokens_output=3, tokens_cached=2)))
        assert app._tokens_input == 20
        assert app._tokens_output == 6
        usage = str(app.query_one("#usage", Static).render())
        assert "total ↑ 20 ↓ 6 · cached 4 (20%)" in usage


def test_tool_summaries_stay_on_one_short_line():
    from max_ai.interface.cli.blocks import tool_summary

    script = "cat > plan.py << 'EOF'\n" + "x = 1\n" * 200 + "EOF"
    assert tool_summary("bash", {"command": script}) == "cat > plan.py << 'EOF' … (+201 lines)"
    assert tool_summary("write_file", {"file_path": "a.py", "content": "x\n" * 300}) == "a.py"
    assert len(tool_summary("bash", {"command": "echo " + "a" * 500})) == 100


def _notes(app):
    from max_ai.interface.cli.blocks import NoteLine
    return [str(note.render()) for note in app.query(NoteLine)]


@pytest.mark.asyncio
async def test_mcp_servers_are_listed_at_start_and_with_slash_mcp(tmp_path, monkeypatch):
    from mcp import Client
    from mcp.server import MCPServer

    from max_ai.capabilities.mcp import StdioMCPServerConfig
    from max_ai.capabilities.mcp import client_manager as module
    from max_ai.types.tools import ToolApprovalMode

    server = MCPServer("acme_hr")

    @server.tool()
    async def send_email(to: str) -> str:
        return to

    @server.tool()
    async def calculate(a: int) -> int:
        return a

    monkeypatch.setattr(module, "create_mcp_client", lambda config, *_: Client(server))
    config = StdioMCPServerConfig(server_id="acme_hr", command="unused", tool_approval_modes={
        "send_email": ToolApprovalMode.ASK_APPROVED, "calculate": ToolApprovalMode.AUTO_APPROVED})
    agent = Agent("test", "d", "i", EchoLLM(), mcp=[config], sandbox=LocalSandbox(str(tmp_path / "work")))
    app = MaxAIApp(agent)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert any("acme_hr" in note for note in _notes(app))
        await app._run_command("/mcp")
        await pilot.pause()
        await pilot.pause(0.5)
        # The window of the agent opens at its MCP tab: the server, then its tools.
        screen = app.screen
        assert isinstance(screen, PanelScreen) and screen.at == "MCP"
        listing = [entry.line.plain for entry in screen.tabs["MCP"]]
        assert "acme_hr" in listing[0] and "2 tools" in listing[0]
        assert any("send_email" in line and "asks" in line for line in listing)
        assert any("calculate" in line and "auto" in line for line in listing)
        await pilot.press("escape")
        await pilot.pause(0.3)
        assert not isinstance(app.screen, PanelScreen)
    await agent.close()


@pytest.mark.asyncio
async def test_clicking_a_menu_command_runs_it(tmp_path):
    app = make_app(tmp_path)
    async with app.run_test(size=(120, 40)) as pilot:
        prompt = app.query_one(TextArea)
        prompt.text = "/hel"
        await pilot.pause()
        await pilot.click("#menu", offset=(3, 0))
        await pilot.pause()
        # /help opens in a window of its own over the chat; esc closes it.
        assert isinstance(app.screen, HelpScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert not isinstance(app.screen, HelpScreen)


@pytest.mark.asyncio
async def test_the_start_screen_shows_until_something_is_said(tmp_path):
    app = make_app(tmp_path)
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        main = app.query_one("#main")
        assert main.has_class("-home") and app.query_one("#home").display
        await app._write_user("hola")
        await pilot.pause()
        assert not main.has_class("-home") and not app.query_one("#home").display


@pytest.mark.asyncio
async def test_a_resumed_one_message_session_stays_in_sight(tmp_path):
    from max_ai.capabilities.session_store import LocalSessionStore

    store = LocalSessionStore(tmp_path / "sessions")
    await store.save(RunContext(user_id="marvin", session_id="one", messages=[UserMessage(source="marvin", content="hola")]))
    agent = Agent("test", "d", "i", EchoLLM(), sandbox=LocalSandbox(str(tmp_path / "work")))
    app = MaxAIApp(agent, store=store, user_id="marvin", session_id="one")
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        # As many widgets as at the start (the message and the notice), but not the same ones.
        assert not app.query_one("#main").has_class("-home")
        assert app.query_one("#transcript").display


@pytest.mark.asyncio
async def test_the_workspace_panel_opens_a_text_file_and_names_a_pdf(tmp_path):
    app = make_app(tmp_path)
    async with app.run_test(size=(120, 40)) as pilot:
        root = app.workspace_root
        (root / "app.py").write_text("print('hola')\n")
        (root / "informe.pdf").write_bytes(b"%PDF-1.4\x00")
        await pilot.press("ctrl+b")
        await pilot.pause(0.3)
        assert app.query_one("#sidebar").display
        app._open_file("app.py")
        await pilot.pause(0.3)
        assert app.query_one("#preview").display
        assert "app.py" in str(app.query_one("#preview-title", Static).render())
        app._open_file("informe.pdf")
        await pilot.pause(0.3)
        assert "can't be shown" in str(app.query_one("#preview-body", Static).render())
        app._open_file("gone.py")  # listed once, deleted since
        await pilot.pause(0.3)
        assert "Could not read" in str(app.query_one("#preview-body", Static).render())
        outside = tmp_path / "secret.txt"
        outside.write_text("not for the panel")
        (root / "link.txt").symlink_to(outside)
        app._open_file("link.txt")  # a link out of the workspace is not followed
        await pilot.pause(0.3)
        body = str(app.query_one("#preview-body", Static).render())
        assert "Could not read" in body and "not for the panel" not in body
        os.mkfifo(root / "pipe")
        app._open_file("app.py")
        await pilot.pause(0.3)
        app._open_file("pipe")  # a pipe is not opened: it would wait for a writer
        await pilot.pause(0.3)
        assert "Could not read" in str(app.query_one("#preview-body", Static).render())
        await pilot.press("escape")
        await pilot.pause()
        assert not app.query_one("#preview").display
        await pilot.press("escape")
        await pilot.pause()
        assert not app.query_one("#sidebar").display


@pytest.mark.asyncio
async def test_a_file_still_loading_when_the_panel_closes_does_not_open_later(tmp_path):
    app = make_app(tmp_path)

    async def slow(path):
        await asyncio.sleep(0.5)
        return "late"

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.press("ctrl+b")
        await pilot.pause(0.3)
        app._read_file = slow
        app._open_file("slow.py")
        await pilot.pause(0.1)
        await pilot.press("escape")  # closes the panel while the file is read
        await pilot.press("ctrl+b")
        await pilot.pause(0.8)
        assert app.query_one("#sidebar").display and not app.query_one("#preview").display


@pytest.mark.parametrize("swap", ["link out after the open", "file in after a link out was opened"])
def test_a_file_swapped_while_it_is_opened_is_not_read(tmp_path, monkeypatch, swap):
    root, outside = tmp_path / "ws", tmp_path / "secret.txt"
    root.mkdir()
    outside.write_text("not for the panel")
    target = root / "notes.txt"
    if swap.startswith("link out"):
        target.write_text("hola")
    else:
        target.symlink_to(outside)
    fstat = os.fstat

    def swapped(fd):
        # Between the open and the checks, someone replaces what the name leads to.
        target.unlink()
        if swap.startswith("link out"):
            target.symlink_to(outside)
        else:
            target.write_text("hola")
        monkeypatch.setattr(os, "fstat", fstat)
        return fstat(fd)

    monkeypatch.setattr(os, "fstat", swapped)
    with pytest.raises(OSError):
        read_inside(str(root), "notes.txt", 100)


def test_a_file_of_the_workspace_is_read_up_to_the_limit(tmp_path):
    (tmp_path / "a.txt").write_text("abcdef")
    assert read_inside(str(tmp_path), "a.txt", 4) == b"abcd"


@pytest.mark.asyncio
async def test_a_session_switch_drops_a_preview_still_loading(tmp_path):
    app = make_app(tmp_path)

    async def slow_read(path):
        await asyncio.sleep(0.2)
        return "of the last conversation"

    async def slow_replay(ctx):
        await asyncio.sleep(0.6)

    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.press("ctrl+b")
        await pilot.pause(0.3)
        app._read_file, app._replay = slow_read, slow_replay
        app._open_file("old.py")
        await pilot.pause(0.05)
        switch = asyncio.create_task(app._switch_to("other", "Another conversation."))
        await pilot.pause(0.4)  # the read would be done; the redraw is not
        assert not app.query_one("#preview").display
        await switch


def _question_response(*questions: tuple[str, list[str]]):
    ctx = RunContext()
    records = []
    for index, (text, options) in enumerate(questions):
        record = ToolCallRecord(id=f"q{index}", tool_name=AskUserTool.TOOL_NAME, parameters=_ask(text, options))
        record.await_user_input()
        ctx.tool_state.add(record)
        records.append(record)
    return records, ctx


@pytest.mark.asyncio
async def test_a_number_key_picks_the_option(tmp_path):
    app = make_app(tmp_path)
    (record,), response = _question_response(("Format?", ["CSV", "JSON", "XML"]))
    async with app.run_test(size=(120, 45)) as pilot:
        app._busy = True
        worker = asyncio.create_task(_resolve(app, response))
        await pilot.pause()
        await pilot.press("2")  # no enter needed
        await asyncio.wait_for(worker, 2)
        assert record.result.result == {"answers": {"Format?": "JSON"}} and app.query_one(TextArea).text == ""


@pytest.mark.asyncio
async def test_other_is_typed_inside_the_question_box(tmp_path):
    from textual.widgets import Input

    from max_ai.interface.cli.blocks import QuestionForm

    app = make_app(tmp_path)
    (record,), response = _question_response(("Format?", ["CSV", "JSON"]))
    async with app.run_test(size=(120, 45)) as pilot:
        app._busy = True
        worker = asyncio.create_task(_resolve(app, response))
        await pilot.pause()
        await pilot.press("3")  # "Other"
        await pilot.pause()
        field = app.query_one(QuestionForm).query_one(Input)
        assert app.focused is field
        # esc goes back to the options without cancelling the turn.
        await pilot.press("escape")
        assert app.focused is app.query_one(TextArea) and not worker.done()
        await pilot.press("3")
        await pilot.press(*"parquet", "enter")
        await asyncio.wait_for(worker, 2)
        assert record.result.result == {"answers": {"Format?": "parquet"}}
        summary = str(app.query_one(QuestionForm).query_one(".summary", Static).render())
        assert "Format? → parquet" in summary


def _multi_select_response():
    params = {"questions": [{
        "question": "Files?", "multi_select": True,
        "options": [{"label": "a"}, {"label": "b", "description": "the second"}, {"label": "c"}],
    }]}
    record = ToolCallRecord(id="q", tool_name=AskUserTool.TOOL_NAME, parameters=params)
    record.await_user_input()
    ctx = RunContext()
    ctx.tool_state.add(record)
    return record, ctx


async def _press(pilot, *keys):
    for key in keys:
        await pilot.press(key)
        await pilot.pause()


@pytest.mark.asyncio
async def test_multi_select_toggles_and_confirms_on_submit(tmp_path):
    from max_ai.interface.cli.blocks import OptionRow, QuestionForm

    app = make_app(tmp_path)
    record, response = _multi_select_response()
    async with app.run_test(size=(120, 45)) as pilot:
        app._busy = True
        worker = asyncio.create_task(_resolve(app, response))
        await pilot.pause()
        await _press(pilot, "1", "2", "1")  # the last one takes "a" back
        form = app.query_one(QuestionForm)
        lines = [str(row.render()) for row in form.query(OptionRow) if row.has_class("-current")]
        assert "[ ] a" in lines[0] and "[x] b" in lines[1]
        assert "select all that apply" in str(form.query_one(".question", Static).render())
        assert not worker.done()  # marking never sends
        await _press(pilot, "right", "enter")
        await asyncio.wait_for(worker, 2)
        assert record.result.result == {"answers": {"Files?": ["b"]}}
        assert "Files? → b" in str(form.query_one(".summary", Static).render())


@pytest.mark.asyncio
async def test_multi_select_other_adds_to_the_selection(tmp_path):
    app = make_app(tmp_path)
    record, response = _multi_select_response()
    async with app.run_test(size=(120, 45)) as pilot:
        app._busy = True
        worker = asyncio.create_task(_resolve(app, response))
        await pilot.pause()
        await _press(pilot, "1", "4")  # "Other"
        await pilot.press(*"mine", "enter")
        await pilot.pause()
        await _press(pilot, "right", "enter")
        await asyncio.wait_for(worker, 2)
    assert record.result.result == {"answers": {"Files?": ["a", "mine"]}}


@pytest.mark.asyncio
async def test_multi_select_with_nothing_marked_is_not_answered(tmp_path):
    app = make_app(tmp_path)
    record, response = _multi_select_response()
    async with app.run_test(size=(120, 45)) as pilot:
        app._busy = True
        worker = asyncio.create_task(_resolve(app, response))
        await pilot.pause()
        await _press(pilot, "right", "enter")
        await asyncio.wait_for(worker, 2)
    assert "did not answer" in record.result.result["answers"]["Files?"]


@pytest.mark.asyncio
async def test_esc_keeps_what_the_turn_already_did(tmp_path):
    app = make_app(tmp_path)
    started = asyncio.Event()

    async def steps(ctx, *given):
        ctx.messages.append(UserMessage(source="u", content=ctx.inbox.pop()))
        ctx.messages.append(AssistantMessage(source="a", content="", tool_calls=[
            ToolCall(id="p", tool_name="pay", parameters={})]))
        ctx.tool_state.add(ToolCallRecord(id="p", tool_name="pay", parameters={}))
        started.set()
        await asyncio.Event().wait()  # runs until esc
        yield  # pragma: no cover

    app.agent._steps = steps
    async with app.run_test() as pilot:
        app._start_turn("hola")
        await asyncio.wait_for(started.wait(), 2)
        await pilot.press("escape")
        while app._busy:
            await pilot.pause(0.01)
        messages = app.context.messages
    assert [m.role for m in messages] == ["user", "assistant", "tool", "user"]
    assert messages[0].content == "hola" and messages[2].success is False
    assert messages[3].content.endswith(harness.TURN_INTERRUPTED)
    assert app.context.tool_state.records["p"].is_consumed


@pytest.mark.asyncio
async def test_submit_accepts_unanswered_questions(tmp_path):
    app = make_app(tmp_path)
    ctx = RunContext()
    params = {"questions": [
        {"question": "A?", "options": [{"label": "x"}, {"label": "y"}]},
        {"question": "B?", "options": [{"label": "z"}, {"label": "w"}]},
    ]}
    record = ToolCallRecord(id="q", tool_name=AskUserTool.TOOL_NAME, parameters=params)
    record.await_user_input()
    ctx.tool_state.add(record)
    response = ctx
    async with app.run_test(size=(120, 45)) as pilot:
        app._busy = True
        worker = asyncio.create_task(_resolve(app, response))
        await pilot.pause()
        await pilot.press("1")  # answers A?, moves on to B?
        await pilot.pause()
        await pilot.press("right")  # the Submit tab
        await pilot.pause()
        await pilot.press("enter")
        await asyncio.wait_for(worker, 2)
    answers = record.result.result["answers"]
    assert answers["A?"] == "x" and "did not answer" in answers["B?"]


@pytest.mark.asyncio
async def test_a_number_key_answers_an_approval(tmp_path):
    app = make_app(tmp_path)
    ctx = RunContext()
    record = ToolCallRecord(id="a", tool_name="send_email", parameters={})
    ctx.tool_state.add(record)
    response = ctx
    async with app.run_test() as pilot:
        app._busy = True
        worker = asyncio.create_task(_resolve(app, response))
        await pilot.pause()
        await pilot.press("1")  # Yes, allow once
        await asyncio.wait_for(worker, 2)
        assert not record.is_pending_approval and record.status.value == "approved"


@pytest.mark.asyncio
async def test_status_shows_a_model_retry_until_the_answer_comes(tmp_path):
    app = make_app(tmp_path)
    async with app.run_test():
        app._begin_busy()
        await app._write_event(ModelRetryEvent(
            source="a", attempt=1, max_attempts=4, delay=4.2, reason="rate_limit"))
        status = str(app.query_one("#status", Static).render())
        assert "Retrying in 4s" in status and "rate limit, try 2/4" in status
        await app._write_event(ModelResponseEvent(source="a", response=""))
        assert "Thinking" in str(app.query_one("#status", Static).render())


@pytest.mark.asyncio
async def test_an_agent_that_does_not_answer_is_said_above_the_answer(tmp_path):
    from max_ai.capabilities.a2a import A2AAgentConfig
    from max_ai.interface.cli.blocks import AssistantBlock, NoteLine

    agent = Agent("test", "d", "i", EchoLLM(), a2a=[A2AAgentConfig(agent_id="stock", url="http://127.0.0.1:9")])
    app = MaxAIApp(agent)
    async with app.run_test() as pilot:
        app.query_one(TextArea).text = "hello"
        await pilot.press("enter")
        async with asyncio.timeout(10):
            while not app.query(AssistantBlock) or app._busy:
                await pilot.pause(0.05)
        drawn = [block for block in app.query("NoteLine, AssistantBlock")]
        lines = [str(block.render()) if isinstance(block, NoteLine) else "answer" for block in drawn]
        said = "○ Agent stock is not connected: it does not answer. It is tried again later."
        assert lines.count(said) == 1 and lines.index(said) < lines.index("answer")


@pytest.mark.asyncio
async def test_the_background_tasks_are_counted_listed_and_told_when_they_end(tmp_path):
    from max_ai.core.event_type import LoopNoticeEvent
    from max_ai.interface.cli.blocks import NoteLine

    (tmp_path / "work").mkdir()
    app = make_app(tmp_path)
    async with app.run_test() as pilot:
        usage = lambda: str(app.query_one("#usage", Static).render())  # noqa: E731
        # 1. None yet: nothing is counted and the panel says so.
        assert "running" not in usage()
        await app._run_command("/tasks")
        assert "None in this conversation." in app.query_one(InfoPanel).body
        # 2. One runs: the line below counts it, and /tasks is the list to stop one.
        box = app._box()
        await box.prepare()
        task_id = await box.start_task(app.context.session_id, "sleep 30", str(tmp_path))
        app.context.tasks[task_id] = "sleep 30"
        await pilot.pause(0.3)
        assert "1 task running" in usage()
        await app._run_command("/tasks")
        await pilot.pause(0.3)
        assert app._form is not None
        # esc leaves it running.
        await pilot.press("escape")
        await pilot.pause(0.3)
        assert app._form is None and not app._busy
        assert (await box.tasks(app.context.session_id, lines=0))[0].state.value == "running"
        # A command the model leaves running: its block says so and one line gives its number.
        from max_ai.core.event_type import ToolCallEvent, ToolCallResponseEvent
        from max_ai.interface.cli.blocks import ToolBlock
        from max_ai.types.tool_call import ToolResult

        call = {"command": "sleep 30", "description": "Wait", "background": True}
        await app._write_event(ToolCallEvent(source="t", tool_call_id="c1", tool_name="bash", parameters=call))
        await app._write_event(ToolCallResponseEvent(
            source="t", tool_call_id="c1",
            tool_result=ToolResult.success_result("c1", "Started", metadata={"task_id": "1"}),
        ))
        await pilot.pause(0.2)
        assert "Bash  Wait" in app.query_one(ToolBlock)._title().plain
        started = [str(line.render()) for line in app.query(NoteLine)]
        assert any(line.startswith("○ Background task 1 started") for line in started)
        # 3. It ends: the harness's note is shown as one line, verbose or not.
        await box.stop_task(app.context.session_id, task_id)
        del app.context.tasks[task_id]
        await app._write_event(LoopNoticeEvent(
            source="loop", kind="note",
            message="Background task 1: stopped.\nCommand: sleep 30\nIts last lines:\n(none)",
        ))
        await pilot.pause(0.3)
        lines = [str(line.render()) for line in app.query(NoteLine)]
        assert "○ Background task 1 result: stopped · sleep 30" in lines and "running" not in usage()


@pytest.mark.asyncio
async def test_ctrl_g_sends_the_command_that_is_waited_for_to_the_background(tmp_path, monkeypatch):
    from max_ai.capabilities.tools.bash import BashTool
    from max_ai.core.event_type import ToolCallEvent, ToolCallResponseEvent
    from max_ai.interface.cli.blocks import NoteLine, ToolBlock
    from max_ai.types.tool_call import ToolResult

    app = make_app(tmp_path)
    told: list[RunContext] = []
    monkeypatch.setattr(app.agent, "send_to_background", told.append)
    async with app.run_test() as pilot:
        # 1. Nothing runs: the key does nothing.
        await pilot.press("ctrl+g")
        assert told == []
        # 2. A command is waited for: one line names the key, once, and the key tells the agent.
        from max_ai.core.event_type import ToolAutoApprovalEvent

        call = {"command": "pytest -q", "description": "Run the tests"}
        await app._write_event(ToolCallEvent(source="t", tool_call_id="c1", tool_name="bash", parameters=call))
        await app._write_event(ToolAutoApprovalEvent(source="t", tool_call_id="c1", tool_name="bash"))
        await pilot.pause(0.2)
        block = app.query_one(ToolBlock)
        offered = [line for line in app.query(NoteLine) if "send to background" in str(line.render())]
        assert [str(line.render()) for line in offered] == ["○ bash: running |  send to background  ctrl+g"]
        assert "send to" not in block._out().plain
        assert "send to" not in str(app.query_one("#status", Static).render())
        await pilot.press("ctrl+g")
        assert told == [app.context]
        # The button on that line does the same, for a terminal that keeps the key.
        column = str(offered[0].render()).index("send to")
        await pilot.click(offered[0], offset=(column + 2, 0))
        assert told == [app.context, app.context]
        # 3. It went: the card says so in one line, and one line gives its number.
        await app._write_event(ToolCallResponseEvent(
            source="t", tool_call_id="c1",
            tool_result=ToolResult.success_result("c1", BashTool.SENT.format(id="1"), metadata={"task_id": "1"}),
        ))
        await pilot.pause(0.2)
        assert "Bash  Run the tests" in block._title().plain
        assert "sent to the background as task 1" in block._out().plain
        assert "The user sent" not in block._out().plain
        lines = [str(line.render()) for line in app.query(NoteLine)]
        assert any(line.startswith("○ Background task 1 started") for line in lines)
        # An approved call says it on the line of its approval: one line, not two.
        record = ToolCallRecord(id="c2", tool_name="bash", parameters=call)
        app.context.tool_state.add(record)
        await app._apply_approval(record, 0, [])
        await app._write_event(ToolCallResponseEvent(
            source="t", tool_call_id="c2",
            tool_result=ToolResult.success_result("c2", BashTool.SENT.format(id="2"), metadata={"task_id": "2"}),
        ))
        await pilot.pause(0.2)
        lines = [str(line.render()) for line in app.query(NoteLine)]
        assert "○ bash: approved once · background task 2 started · /tasks lists them" in lines
        assert not any("Background task 2" in line for line in lines)
        # A command the model itself left running never offers the key.
        asked = ToolBlock("bash", {**call, "background": True})
        assert not asked.can_send


@pytest.mark.asyncio
async def test_a_compaction_is_shown_while_it_runs_and_then_with_its_tokens(tmp_path):
    from max_ai.core.event_type import CompactionEvent, CompactionStartEvent
    from max_ai.interface.cli.blocks import CompactionBlock

    app = make_app(tmp_path)
    async with app.run_test():
        app._begin_busy()
        # 1. It starts: a line says so while the summary is written.
        await app._write_event(CompactionStartEvent(source="loop", strategy="SummaryCompaction"))
        block = app.query_one(CompactionBlock)
        assert "Compacting context" in block._header().plain and block.has_class("-collapsed")
        frame = block._frame
        app._tick()  # it moves while it waits
        assert block._frame == frame + 1
        # 2. It ends: the same line tells what it kept and the tokens before and after.
        await app._write_event(CompactionEvent(
            source="loop", strategy="SummaryCompaction", changed=True, kept_message_count=4,
            tokens_before=87_917, tokens_after=32_577, summary="Goal: g", removed=34,
        ))
        assert "Compacted" in block._header().plain and "tokens" in block._header().plain
        assert len(app.query(CompactionBlock)) == 1
        # 3. One that took nothing out leaves no line, and one the turn was stopped in neither.
        await app._write_event(CompactionStartEvent(source="loop", strategy="SummaryCompaction"))
        await app._write_event(CompactionEvent(source="loop", strategy="SummaryCompaction"))
        await app._write_event(CompactionStartEvent(source="loop", strategy="SummaryCompaction"))
        await app._turn_ends()
        await asyncio.sleep(0)
        assert len(app.query(CompactionBlock)) == 1 and app._compacting is None
        # 4. The screen cleared while it runs: its end still draws the line.
        await app._write_event(CompactionStartEvent(source="loop", strategy="SummaryCompaction"))
        await app.action_clear_chat()
        await app._write_event(CompactionEvent(
            source="loop", strategy="SummaryCompaction", changed=True, kept_message_count=4,
            tokens_before=9_000, tokens_after=3_000,
        ))
        await asyncio.sleep(0)
        assert len(app.query(CompactionBlock)) == 1 and "Window slid" in app.query_one(CompactionBlock)._header().plain
