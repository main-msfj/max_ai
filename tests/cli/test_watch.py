"""The CLI, idle: a background task that ends starts its own turn."""

from __future__ import annotations

from max_ai.cli.app import MaxAIApp
from max_ai.cli.blocks import AssistantBlock, NoteLine
from max_ai.config import setting
from tests.cli.test_sessions import idle, make_agent, say


async def start(app, command: str) -> None:
    box = app._box()
    await box.prepare()
    task_id = await box.start_task(app.context.session_id, command, box.session_paths(app.context.session_id)["workspace"])
    app.context.tasks[task_id] = command


async def test_a_task_that_ends_while_nobody_writes_is_told_by_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.05)
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test() as pilot:
            await start(app, "sleep 1; echo finished")
            # 1. While it runs the CLI stays idle, and waits for it.
            await pilot.pause(0.5)
            assert not app._busy and app._watch is not None
            assert list(app.query(AssistantBlock)) == []
            # 2. It ends: nobody wrote, and the turn comes by itself.
            for _ in range(100):
                await pilot.pause(0.05)
                if list(app.query(AssistantBlock)) and not app._busy:
                    break
            lines = [str(line.render()) for line in app.query(NoteLine)]
            assert "○ Background task 1: done, exit code 0." in lines
            assert len(list(app.query(AssistantBlock))) == 1
            # 3. Nothing is expected any more: nobody waits.
            await pilot.pause(0.3)
            assert app.context.tasks == {} and app._watch is None and not app._busy


async def test_writing_while_it_waits_runs_one_turn_not_two(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.05)
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test() as pilot:
            await start(app, "sleep 30")
            await pilot.pause(0.4)
            assert app._watch is not None
            # The user writes: that turn runs, and the wait starts again after it.
            await say(app, pilot, "hola")
            await idle(app, pilot)
            assert [block.text for block in app.query(AssistantBlock)] == ["re: hola"]
            await pilot.pause(0.4)
            assert app._watch is not None and not app._busy
            assert len(list(app.query(AssistantBlock))) == 1


async def test_after_the_last_look_the_task_is_said_and_nobody_asks_again(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.05)
    monkeypatch.setattr(setting, "harness_task_seconds", 0.3)
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test() as pilot:
            await start(app, "sleep 30")
            for _ in range(100):
                await pilot.pause(0.05)
                if app._watched:
                    break
            lines = [str(line.render()) for line in app.query(NoteLine)]
            assert any("Task 1 (sleep 30) is still running." in line for line in lines)
            # The task is still expected, and no new watch starts.
            await pilot.pause(0.5)
            assert app.context.tasks and app._watch is None and not app._busy
