"""The three modes: what each one does with what the rules say of a call."""

import httpx
import pytest

from max_ai.base.tools import ToolContext
from max_ai.capabilities.sandbox.docker import DockerSandbox
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.bash import BashTool
from max_ai.capabilities.tools.filesystem import ReadFileTool
from max_ai.config import setting
from max_ai.core.harness.hook import HarnessToolHook
from max_ai.core.harness.permission import Judge, Permissions
from max_ai.types.permission import PermissionMode
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord

ASK, AUTO, ALWAYS = PermissionMode.ASK, PermissionMode.AUTO, PermissionMode.ALWAYS_APPROVE
RUN, ASKED, DENIED = True, None, False
RULES = {"allow": ["bash(git status:*)"], "ask": ["bash(pytest*)"], "deny": ["bash(wget*)"]}


class Sure:
    """A judge's server that is always sure, and counts what it was asked."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        verdict = {"choice": "safe", "probabilities": {"safe": 0.99, "ask": 0.01}}
        return httpx.Response(200, json={"answers": {"verdict": verdict}})


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(Judge.API_KEY_ENV, "k")


async def decided(mode: PermissionMode, command: str, *, isolated: bool = False, server: Sure | None = None):
    """What a hook in ``mode`` answers for a bash command, with ``RULES`` and a sure judge."""
    judge = Judge("m", transport=httpx.MockTransport(server or Sure()))
    hook = HarnessToolHook(
        permissions=Permissions(rules=RULES), judge=judge, mode=mode, isolated=isolated
    )
    record = ToolCallRecord(id="c1", tool_name="bash", parameters={"command": command})
    return await hook.permission(BashTool(), record, ToolContext(RunContext(user_id="u", session_id="s")))


@pytest.mark.parametrize(
    ("command", "ask", "auto", "always", "always_isolated"),
    [
        ("sudo ls", DENIED, DENIED, DENIED, DENIED),  # denied by the harness
        ("wget http://x", DENIED, DENIED, DENIED, DENIED),  # denied by the user
        ("rm notes.md", ASKED, ASKED, ASKED, RUN),  # dangerous: runs only where the sandbox isolates
        ("pytest -q", ASKED, ASKED, RUN, RUN),  # the user's own ask
        ("git status --short", RUN, RUN, RUN, RUN),  # allowed
        ("ls -la", ASKED, RUN, RUN, RUN),  # no rule, and bash asks: the judge in auto
        ("cat .env", ASKED, ASKED, ASKED, ASKED),  # a file of keys: asked in every mode
        ("cat ../setting.json", ASKED, ASKED, ASKED, ASKED),  # the settings too
    ],
)
async def test_each_mode_does_this_with_what_the_rules_say(command, ask, auto, always, always_isolated):
    assert await decided(ASK, command) is ask
    assert await decided(AUTO, command) is auto
    assert await decided(ALWAYS, command) is always
    assert await decided(ALWAYS, command, isolated=True) is always_isolated


async def test_the_judge_is_asked_only_in_auto():
    server = Sure()
    for mode in (ASK, ALWAYS):
        await decided(mode, "ls -la", server=server)
    assert server.calls == 0
    await decided(AUTO, "ls -la", server=server)
    assert server.calls == 1


async def test_auto_without_a_judge_asks_as_the_mode_ask_does():
    hook = HarnessToolHook(mode=AUTO)
    assert hook.judge is None
    record = ToolCallRecord(id="c1", tool_name="bash", parameters={"command": "ls -la"})
    context = ToolContext(RunContext(user_id="u", session_id="s"))
    assert await hook.permission(BashTool(), record, context) is ASKED


async def test_a_file_of_keys_is_asked_in_always_approve_whatever_the_tool():
    hook = HarnessToolHook(mode=ALWAYS, isolated=True)
    context = ToolContext(RunContext(user_id="u", session_id="s"))
    keys = ToolCallRecord(id="c1", tool_name="read_file", parameters={"path": ".env"})
    notes = ToolCallRecord(id="c2", tool_name="read_file", parameters={"path": "notes.md"})
    assert await hook.permission(ReadFileTool(), keys, context) is ASKED
    assert await hook.permission(ReadFileTool(), notes, context) is RUN


def test_a_conversation_starts_in_the_mode_of_the_settings(monkeypatch: pytest.MonkeyPatch):
    assert setting.harness_permission_mode is ASK and HarnessToolHook().mode is ASK
    monkeypatch.setattr(setting, "harness_permission_mode", AUTO)
    assert HarnessToolHook().mode is AUTO


def test_only_a_sandbox_that_isolates_says_so():
    assert DockerSandbox.isolated and not LocalSandbox.isolated


async def test_the_agent_keeps_a_mode_for_each_users_conversation_and_gives_it_to_the_hook(tmp_path):
    from max_ai.agents import Agent
    from tests.middleware.fakes import FakeClient

    agent = Agent("a", "d", "i", FakeClient(), sandbox=LocalSandbox(str(tmp_path)))
    ana = RunContext(user_id="ana", session_id="s1")
    luis = RunContext(user_id="luis", session_id="s1")  # the same session id, another user
    agent.set_permission_mode(ana, ALWAYS)
    # One user's mode is not another's, and it is not part of what is stored.
    assert agent.permission_mode(ana) is ALWAYS and agent.permission_mode(luis) is ASK
    assert "always-approve" not in agent.to_json(full=True)
    for ctx, mode in ((ana, ALWAYS), (luis, ASK)):
        box = await agent._sandbox(ctx)
        hook = (await agent._dispatcher(await agent._registry(), box, ctx)).hook
        assert isinstance(hook, HarnessToolHook)
        assert hook.mode is mode and hook.isolated is False  # a local sandbox does not isolate
        assert hook.permissions.skills == []  # so no script is trusted
    await agent.close()


def test_two_conversations_without_a_session_do_not_share_a_mode():
    from max_ai.agents import Agent
    from tests.middleware.fakes import FakeClient

    agent = Agent("a", "d", "i", FakeClient())
    first, second = RunContext(user_id="ana"), RunContext(user_id="ana")
    agent.set_permission_mode(first, ALWAYS)
    assert agent.permission_mode(first) is ALWAYS and agent.permission_mode(second) is ASK


async def test_a_sandbox_that_isolates_trusts_the_scripts_of_the_skills_the_agent_was_given(tmp_path):
    from max_ai.agents import Agent
    from max_ai.capabilities.skills.local import LocalSkills
    from tests.middleware.fakes import FakeClient

    class Isolated(LocalSandbox):
        isolated = True  # stands for Docker or E2B: only the flag is looked at

    for name in ("pdf", "other"):
        (tmp_path / "source" / name).mkdir(parents=True)
        (tmp_path / "source" / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Work with {name}\n---\n")
    (tmp_path / "work").mkdir()
    agent = Agent("a", "d", "i", FakeClient(), toolset=[BashTool()],
                  sandbox=Isolated(str(tmp_path / "work")),
                  skills=LocalSkills(str(tmp_path / "source"), ["pdf"]))
    ctx = RunContext(user_id="ana", session_id="s1")
    box = await agent._sandbox(ctx)
    hook = (await agent._dispatcher(await agent._registry(), box, ctx)).hook
    assert isinstance(hook, HarnessToolHook) and box is not None
    # Only the skill it was given, whatever else is in the folder.
    assert hook.permissions.skills == [str(box.layout.skills / "pdf")]
    await agent.close()


async def test_a_change_of_mode_reaches_the_turn_that_is_running():
    from max_ai.agents import Agent
    from tests.middleware.fakes import FakeClient

    agent = Agent("a", "d", "i", FakeClient())
    ctx = RunContext(user_id="ana", session_id="s1")
    agent.set_permission_mode(ctx, ALWAYS)
    dispatcher = await agent._dispatcher(await agent._registry(), None, ctx)
    agent._dispatchers[ctx.user_id, "s1"] = dispatcher  # as while its turn runs
    agent.set_permission_mode(ctx, ASK)
    assert isinstance(dispatcher.hook, HarnessToolHook) and dispatcher.hook.mode is ASK


async def test_a_change_of_mode_while_the_turn_gets_ready_reaches_it(monkeypatch: pytest.MonkeyPatch):
    from max_ai.agents import Agent
    from tests.middleware.fakes import FakeClient, say

    agent = Agent("a", "d", "i", FakeClient(say("done")))
    ctx = RunContext(user_id="ana", session_id="s1")
    agent.set_permission_mode(ctx, ALWAYS)
    built, prompt = [], agent._prompt

    async def dispatcher(*args, **kwargs):
        built.append(await Agent._dispatcher(agent, *args, **kwargs))
        return built[-1]

    async def lowered(*args, **kwargs):
        agent.set_permission_mode(ctx, ASK)  # the host lowers it after the hook was built
        return await prompt(*args, **kwargs)

    monkeypatch.setattr(agent, "_dispatcher", dispatcher)
    monkeypatch.setattr(agent, "_prompt", lowered)
    await agent.run("hola", ctx)
    assert isinstance(built[0].hook, HarnessToolHook) and built[0].hook.mode is ASK
