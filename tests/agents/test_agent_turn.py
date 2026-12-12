"""What the agent does around the loop: a turn that cannot start, the
sandbox made ready once per user, and a rule kept before any turn ran."""

from __future__ import annotations

import asyncio

import pytest

from max_ai.agents import Agent
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.skills.local import LocalSkills
from max_ai.capabilities.tools.bash import BashTool
from max_ai.core.event_type import FatalErrorEvent
from max_ai.core.messages import AssistantMessage, ToolCall, ToolMessage, UserMessage
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord
from tests.middleware.fakes import FakeClient, say


async def test_a_turn_that_cannot_start_keeps_nothing_for_the_next_one(tmp_path):
    # The sandbox's folder is missing: getting ready fails before the loop.
    agent = Agent("a", "d", "i", FakeClient(say("listo")), sandbox=LocalSandbox(str(tmp_path / "work")))
    ctx = RunContext(user_id="u")
    events = []
    with pytest.raises(FileNotFoundError):
        async for event in agent.run_stream_events("hola", ctx):
            events.append(event)
    assert isinstance(events[-1], FatalErrorEvent) and ctx.inbox == []

    # The user tries again: what they said goes once, not twice.
    (tmp_path / "work").mkdir()
    state = await agent.run("hola", ctx)
    assert state.finish_reason == "stop"
    assert [m.text() for m in ctx.messages if isinstance(m, UserMessage)] == ["hola"]
    await agent.close()


class CountedSkills(LocalSkills):
    synced = 0
    fails = False

    async def sync(self, sandbox):
        CountedSkills.synced += 1
        if CountedSkills.fails:
            raise RuntimeError("the source is down")
        return await super().sync(sandbox)


def pdf_skill(tmp_path) -> CountedSkills:
    folder = tmp_path / "source" / "pdf"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("---\nname: pdf\ndescription: Work with pdf files\n---\n")
    (tmp_path / "work").mkdir()
    CountedSkills.synced, CountedSkills.fails = 0, False
    return CountedSkills(str(tmp_path / "source"), ["pdf"])


async def test_the_sandbox_is_made_ready_once_per_user_and_the_skills_synced_once_per_turn(tmp_path):
    agent = Agent(
        "a", "d", "i", FakeClient(), toolset=[BashTool()],
        sandbox=LocalSandbox(str(tmp_path / "work")), skills=pdf_skill(tmp_path),
    )
    ana = RunContext(user_id="ana")
    for task in ("uno", "dos", "tres"):
        await agent.run(task, ana)
    first = agent._boxes["ana"]
    assert CountedSkills.synced == 3  # once per turn
    assert ana.skills is not None and ana.skills["pdf"]["description"] == "Work with pdf files"
    assert set(ana.skills["pdf"]) == {"key", "description"}
    await agent.run("uno", RunContext(user_id="luis"))
    assert CountedSkills.synced == 4 and agent._boxes["ana"] is first  # another user, another sandbox
    await agent.close()


async def test_the_prompt_shows_the_skills_of_the_photo_and_a_source_that_fails_fails_the_turn(tmp_path):
    agent = Agent(
        "a", "d", "i", FakeClient(), toolset=[BashTool()],
        sandbox=LocalSandbox(str(tmp_path / "work")), skills=pdf_skill(tmp_path),
    )
    ana = RunContext(user_id="ana")
    await agent.run("uno", ana)
    photo = ana.skills
    # 1. The prompt reads the photo, not the sandbox.
    ana.skills = {"pdf": {"key": "k", "description": "Seen in the photo"}}
    prompt = await agent._prompt(ana, agent._boxes["ana"], await agent._registry())
    assert "Seen in the photo" in prompt and "Work with pdf files" not in prompt
    # 2. The source fails: the turn fails and the photo is the one it had.
    ana.skills = photo
    CountedSkills.fails = True
    with pytest.raises(RuntimeError):
        await agent.run("dos", ana)
    assert ana.skills == photo
    await agent.close()
    # 3. The same with a sandbox made now: it is not kept.
    agent = Agent("a", "d", "i", FakeClient(), toolset=[BashTool()],
                  sandbox=LocalSandbox(str(tmp_path / "work")),
                  skills=CountedSkills(str(tmp_path / "source"), ["pdf"]))
    with pytest.raises(RuntimeError):
        await agent.run("hola", RunContext(user_id="ana"))
    assert agent._boxes == {}
    await agent.close()


async def test_an_agent_without_skills_has_an_empty_photo(tmp_path):
    (tmp_path / "work").mkdir()
    agent = Agent("a", "d", "i", FakeClient(), sandbox=LocalSandbox(str(tmp_path / "work")))
    ctx = RunContext(user_id="u")
    await agent.run("hola", ctx)
    assert ctx.skills == {}
    await agent.close()


class ListedSandbox(LocalSandbox):
    fails = False

    async def workspace_files(self, session_id: str) -> list[str]:
        if ListedSandbox.fails:
            raise RuntimeError("the sandbox is down")
        return await super().workspace_files(session_id)


async def test_the_session_s_files_are_looked_at_at_the_end_of_each_turn(tmp_path, caplog):
    (tmp_path / "work").mkdir()
    ListedSandbox.fails = False
    command = "mkdir -p d && touch d/a.txt b.txt"
    def asks(call_id: str) -> AssistantMessage:
        return AssistantMessage(source="llm", content="", tool_calls=[
            ToolCall(id=call_id, tool_name="bash", parameters={"command": command, "description": "d"})
        ])
    agent = Agent("a", "d", "i", FakeClient(say("hola"), asks("c1"), say("done"), asks("c2"), say("again")),
                  toolset=[BashTool()], sandbox=ListedSandbox(str(tmp_path / "work")))
    ctx = RunContext(user_id="u", session_id="s1")
    # 1. Plain conversation: looked at too, and there are none.
    await agent.run("hola", ctx)
    assert ctx.workspace_files == []
    # 2. The call waits for approval: nothing ran in the sandbox yet.
    await agent.run("make them", ctx)
    assert ctx.workspace_files == []
    # 3. Approved, the command runs: the files as they are now, sorted.
    await agent.approve(ctx, "c1")
    await agent.run(None, ctx)
    assert ctx.workspace_files == ["b.txt", "d/a.txt"]
    # 4. They cannot be listed: the last list stays and the turn ends well.
    ListedSandbox.fails = True
    await agent.run("again", ctx)
    await agent.approve(ctx, "c2")
    assert (await agent.run(None, ctx)).finish_reason == "stop"
    assert ctx.workspace_files == ["b.txt", "d/a.txt"]
    assert "The files of session s1 could not be listed" in caplog.text
    await agent.close()


async def test_always_keeps_the_rule_before_any_turn_has_run(tmp_path):
    (tmp_path / "work").mkdir()
    agent = Agent("a", "d", "i", FakeClient(), toolset=[BashTool()],
                  sandbox=LocalSandbox(str(tmp_path / "work")))
    # A session opened again: the call waits and no turn has run in this process.
    ctx = RunContext(user_id="u")
    ctx.tool_state.add(ToolCallRecord(
        id="a", tool_name="bash", parameters={"command": "npm test", "description": "d"}))
    assert await agent.approve(ctx, "a", always=True) is True
    # Kept in what the user chose, for the host to save: the sandbox is not started for it.
    assert agent.policy.permission.allow == ["bash(npm test)"]
    assert agent.policy.permission.to_yaml() == "allow:\n- bash(npm test)\n"
    assert agent._boxes == {}
    await agent.close()


# -------- deferred tools: few go loaded, many are searched ---------------------------
def records(query: str) -> str:
    """Search the customer records by name or email."""
    return query


async def test_few_deferred_tools_go_loaded_without_the_tools_that_find_them():
    from max_ai.capabilities.stacks.builder import PromptBuilder
    from max_ai.capabilities.tools.decorator import tool as as_tool

    few = as_tool(records, name="search_records", deferred=True)
    agent = Agent("a", "d", "i", FakeClient(say("listo")), toolset=[few])
    registry = await agent._registry()
    names = [tool.name for tool in registry.loaded_tools()]
    # The model gets it on every request, and nothing to search with.
    assert "search_records" in names and "search_tools" not in names and "call_tool" not in names
    assert registry.deferred_tools() == []
    assert PromptBuilder([], registry).tool_variables()["deferred_tools"] == []
    # The developer's tool is not changed: another agent may still defer it.
    assert few.deferred


async def test_many_deferred_tools_are_found_with_search_tools(monkeypatch):
    from max_ai.capabilities.tools.decorator import tool as as_tool
    from max_ai.config import setting

    monkeypatch.setattr(setting, "harness_deferred_tools_min_tokens", 10)
    many = as_tool(records, name="search_records", deferred=True)
    registry = await Agent("a", "d", "i", FakeClient(say("listo")), toolset=[many])._registry()
    names = [tool.name for tool in registry.loaded_tools()]
    assert "search_records" not in names and {"search_tools", "call_tool"} <= set(names)
    assert [tool.name for tool in registry.deferred_tools()] == ["search_records"]


# -------- skills: the tools get the ones the agent was given, no other ---------------
async def test_the_tools_are_told_which_skills_the_agent_was_given(tmp_path):
    for name in ("pdf", "other"):
        (tmp_path / "source" / name).mkdir(parents=True)
        (tmp_path / "source" / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Work with {name}\n---\n")
    (tmp_path / "work").mkdir()
    agent = Agent("a", "d", "i", FakeClient(), toolset=[BashTool()],
                  sandbox=LocalSandbox(str(tmp_path / "work")),
                  skills=LocalSkills(str(tmp_path / "source"), ["pdf"]))
    ctx = RunContext(user_id="u")
    box = await agent._sandbox(ctx)
    dispatcher = await agent._dispatcher(await agent._registry(), box, ctx)
    assert dispatcher.skills == ("pdf",)
    # Without skills the tools are told there is none to read.
    plain = Agent("a", "d", "i", FakeClient(), sandbox=LocalSandbox(str(tmp_path / "work")))
    assert (await plain._dispatcher(await plain._registry(), None, ctx)).skills == ()
    await agent.close()


class ClosedSandbox(LocalSandbox):
    closed: list[str] = []

    async def close(self) -> None:
        ClosedSandbox.closed.append(self.identifier)


async def test_an_idle_sandbox_is_closed_and_made_again_when_its_user_returns(tmp_path, monkeypatch):
    from max_ai.config import setting

    (tmp_path / "work").mkdir()
    ClosedSandbox.closed = []
    agent = Agent("a", "d", "i", FakeClient(), sandbox=ClosedSandbox(str(tmp_path / "work")))
    ana, luis = RunContext(user_id="ana"), RunContext(user_id="luis")
    await agent.run("uno", ana)
    await agent.run("uno", luis)
    first = agent._boxes["ana"]

    # 1. Both used a moment ago: a new turn closes nobody's.
    await agent.run("dos", luis)
    assert ClosedSandbox.closed == [] and set(agent._boxes) == {"ana", "luis"}

    # 2. Ana has been away longer than a sandbox lives: Luis's turn releases hers.
    agent._used["ana"] -= setting.harness_sandbox_seconds + 1
    await agent.run("tres", luis)
    assert ClosedSandbox.closed == ["ana"] and set(agent._boxes) == {"luis"}

    # 3. One whose turn is going is never closed, however old its mark.
    agent._used["luis"] -= setting.harness_sandbox_seconds + 1
    async with agent._lock(luis):
        await agent._release_idle()
    assert ClosedSandbox.closed == ["ana"]

    # 4. Ana comes back: she gets a new one, and closing the agent closes the rest.
    await agent.run("dos", ana)
    assert agent._boxes["ana"] is not first
    await agent.close()
    assert sorted(ClosedSandbox.closed) == ["ana", "ana", "luis"] and agent._boxes == {}


async def test_closing_the_agent_stops_the_background_tasks(tmp_path, caplog):
    (tmp_path / "work").mkdir()
    agent = Agent("a", "d", "i", FakeClient(), toolset=[BashTool()],
                  sandbox=ClosedSandbox(str(tmp_path / "work")))
    ClosedSandbox.closed = []
    box = await agent._sandbox(RunContext(user_id="u"))
    await box.start_task("s1", "sleep 30", str(tmp_path))
    await agent.close()
    assert (await box.tasks("s1"))[0].state == "stopped" and ClosedSandbox.closed == ["u"]

    # Tasks that cannot be stopped never keep the sandbox from closing.
    class Broken(ClosedSandbox):
        async def stop_tasks(self) -> None:
            raise RuntimeError("the sandbox is down")

    agent = Agent("a", "d", "i", FakeClient(), sandbox=Broken(str(tmp_path / "work")))
    await agent._sandbox(RunContext(user_id="ana"))
    await agent.close()
    assert ClosedSandbox.closed == ["u", "ana"]
    assert "The background tasks could not be stopped" in caplog.text


async def test_a_command_the_turn_waits_for_can_be_sent_to_the_background(tmp_path):
    (tmp_path / "work").mkdir()
    command = "sleep 20"
    asks = AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="c1", tool_name="bash", parameters={"command": command, "description": "d"})
    ])
    agent = Agent("a", "d", "i", FakeClient(asks, say("it goes on")), toolset=[BashTool()],
                  sandbox=LocalSandbox(str(tmp_path / "work")))
    ctx = RunContext(user_id="u", session_id="s1")
    # Nothing runs yet: telling it changes nothing.
    agent.send_to_background(ctx)
    await agent.run("wait for it", ctx)
    await agent.approve(ctx, "c1")
    # The turn waits for the command until it is told to stop waiting.
    turn = asyncio.create_task(agent.run(None, ctx))
    await asyncio.sleep(1)
    assert not turn.done()
    agent.send_to_background(ctx)
    state = await asyncio.wait_for(turn, 10)
    # The turn went on, and the command is a task the model knows about.
    assert state.message is not None and state.message.text() == "it goes on"
    assert ctx.tasks == {"1": command}
    # A closed call leaves the records when the turn ends: its answer is in the messages.
    assert ctx.tool_state.records == {}
    answer = next(m for m in ctx.messages if isinstance(m, ToolMessage) and m.tool_call_id == "c1")
    assert BashTool.SENT.format(id="1") in answer.text()
    box = await agent._sandbox(ctx)
    assert (await box.tasks("s1"))[0].state == "running"
    await agent.close()
    assert (await box.tasks("s1"))[0].state == "stopped"


class KeptSandbox(LocalSandbox):
    kept: list[float] = []
    fails = False

    async def keep(self, seconds: float) -> None:
        if KeptSandbox.fails:
            raise RuntimeError("the provider said no")
        KeptSandbox.kept.append(seconds)


async def test_the_end_of_a_turn_tells_the_sandbox_how_long_to_stay_on(tmp_path, monkeypatch):
    from max_ai.config import setting

    (tmp_path / "work").mkdir()
    KeptSandbox.kept, KeptSandbox.fails = [], False
    agent = Agent("a", "d", "i", FakeClient(), sandbox=KeptSandbox(str(tmp_path / "work")))
    ana = RunContext(user_id="ana", session_id="s1")
    # 1. Nothing left running: the idle time.
    await agent.run("uno", ana)
    assert KeptSandbox.kept == [setting.harness_sandbox_idle_seconds]
    # 2. A task left running: the task time.
    box = agent._boxes["ana"]
    ana.tasks[await box.start_task("s1", "sleep 30", str(tmp_path / "work"))] = "sleep 30"
    await agent.run("dos", ana)
    assert KeptSandbox.kept[-1] == pytest.approx(setting.harness_task_seconds, abs=1)
    # Another session of hers ends with nothing running: the task keeps what is left of its time.
    await agent.run("otra", RunContext(user_id="ana", session_id="s9"))
    assert KeptSandbox.kept[-1] == pytest.approx(setting.harness_task_seconds, abs=5)
    # Another user is not given that time.
    await agent.run("hola", RunContext(user_id="luis", session_id="s1"))
    assert KeptSandbox.kept[-1] == setting.harness_sandbox_idle_seconds
    # 3. Another session of hers is at work: its commands keep it on, nothing is told.
    told = len(KeptSandbox.kept)
    async with agent._lock(RunContext(user_id="ana", session_id="s2")):
        await agent.run("tres", ana)
    assert len(KeptSandbox.kept) == told
    # 4. A sandbox that cannot be told does not break the turn.
    KeptSandbox.fails = True
    assert (await agent.run("cuatro", ana)).finish_reason == "stop"
    await box.stop_task("s1", "1")
    await agent.close()
