"""The CLI, idle: a background task that ends starts its own turn."""

from __future__ import annotations

import asyncio

from max_ai.background import BackgroundType, BackgroundWatcher
from max_ai.base.sandbox import TaskStatus
from max_ai.config import setting
from max_ai.interface.cli.app import MaxAIApp
from max_ai.interface.cli.blocks import AssistantBlock, NoteLine
from max_ai.interface.cli.widgets import InfoPanel
from tests.cli.test_sessions import idle, make_agent, say


async def start(app, command: str) -> None:
    box = app._box()
    await box.prepare()
    task_id = await box.start_task(app.context.session_id, command, box.session_paths(app.context.session_id)["workspace"])
    app.context.tasks[task_id] = command
    # As at the end of the turn that started it: the server waits for it to end.
    if app.talk.watch is None:
        app.talk.watch = asyncio.create_task(app.server._watch(app.talk))


async def test_a_task_that_ends_while_nobody_writes_is_told_by_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.05)
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test() as pilot:
            await start(app, "sleep 1; echo finished")
            # 1. While it runs the CLI stays idle, and waits for it.
            await pilot.pause(0.5)
            assert not app._busy and app.talk.watch is not None
            assert list(app.query(AssistantBlock)) == []
            # 2. It ends: nobody wrote, and the turn comes by itself.
            for _ in range(100):
                await pilot.pause(0.05)
                if list(app.query(AssistantBlock)) and not app._busy:
                    break
            lines = [str(line.render()) for line in app.query(NoteLine)]
            assert "○ Background task 1 result: done, exit code 0 · sleep 1; echo finished" in lines
            assert len(list(app.query(AssistantBlock))) == 1
            # 3. Nothing is expected any more: nobody waits.
            await pilot.pause(0.3)
            assert app.context.tasks == {} and app.talk.watch is None and not app._busy


async def test_writing_while_it_waits_runs_one_turn_not_two(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.05)
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test() as pilot:
            await start(app, "sleep 30")
            await pilot.pause(0.4)
            assert app.talk.watch is not None
            # The user writes: that turn runs, and the wait starts again after it.
            await say(app, pilot, "hola")
            await idle(app, pilot)
            assert len(list(app.query(AssistantBlock))) == 1
            # The model and the user are told that the task goes on.
            lines = [str(line.render()) for line in app.query(NoteLine)]
            assert "○ Background task 1 is still running · sleep 30" in lines
            await pilot.pause(0.4)
            assert app.talk.watch is not None and not app._busy
            assert len(list(app.query(AssistantBlock))) == 1


async def test_after_the_last_look_the_task_is_said_and_nobody_asks_again(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.05)
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test() as pilot:
            await start(app, "sleep 30")
            # Only the watch is short: the task keeps its own, long, time.
            monkeypatch.setattr(setting, "harness_task_seconds", 0.3)
            for _ in range(100):
                await pilot.pause(0.05)
                if app.talk.watch is None:
                    break
            lines = [str(line.render()) for line in app.query(NoteLine)]
            assert any("Task 1 (sleep 30) is still running." in line for line in lines)
            # The task is still expected, and no new watch starts.
            await pilot.pause(0.5)
            assert app.context.tasks and app.talk.watch is None and not app._busy


async def test_tasks_stops_the_one_picked_and_no_turn_starts_for_it(tmp_path, monkeypatch):
    monkeypatch.setattr(setting, "harness_task_watch_seconds", 0.05)
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test() as pilot:
            await start(app, "sleep 30")
            await start(app, "sleep 31")
            # 1. /tasks lists the two that run; the second is picked.
            app.query_one("#prompt").text = "/tasks"
            await pilot.press("enter")
            await pilot.pause(0.3)
            await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause(0.5)
            states = {task.id: task.state.value for task in await app._box().tasks("demo1", lines=0)}
            assert states == {"1": "running", "2": "stopped"}
            lines = [str(line.render()) for line in app.query(NoteLine)]
            assert any("Stopped. The agent" in line for line in lines)
            # 2. The line below counts one, and the stop starts no turn of its own.
            await pilot.pause(0.6)
            assert app._tasks_shown == 1 and not app._busy
            assert list(app.query(AssistantBlock)) == []
            # 3. The next message tells the model, and the task is no longer expected.
            await say(app, pilot, "hola")
            await idle(app, pilot)
            assert list(app.context.tasks) == ["1"] and app._tasks_shown == 1
            assert any("Background task 2 result: stopped" in line for line in
                       [str(line.render()) for line in app.query(NoteLine)])


async def test_a_task_on_a_remote_agent_is_counted_and_seen_by_the_host(tmp_path):
    (tmp_path / "work").mkdir()
    async with make_agent(tmp_path) as agent:
        app = MaxAIApp(agent, user_id="marvin", session_id="demo1")
        async with app.run_test() as pilot:
            # 1. Expected like any other: the line below counts it.
            app.context.a2a_tasks["billing/t1"] = {
                "task_id": "t1", "agent_id": "billing", "tool_name": "agent_billing", "name": "the slow report",
            }
            assert BackgroundWatcher.expected(app.context) == {(BackgroundType.A2A, "billing/t1")}
            assert app._tasks_running() == 1
            # 2. The host sees it by what was asked; its agent is not configured here, so it was lost.
            (task,) = await agent.background(app.context)
            assert (task.type, task.name) == (BackgroundType.A2A, "agent_billing: the slow report")
            assert task.state is TaskStatus.LOST
            # 3. /tasks lists it with bash's: its kind, its id, how it is and what was asked.
            await app._run_command("/tasks")
            await pilot.pause(0.1)
            listed = str(app.query_one(InfoPanel).body)
            assert "a2a" in listed and "t1" in listed and "lost" in listed
            assert "agent_billing: the slow report" in listed
