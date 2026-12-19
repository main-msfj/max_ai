"""The three modes: what each one does with what the rules say of a call."""

import httpx
import pytest

from max_ai.base.tools import ToolContext
from max_ai.capabilities.sandbox.docker import DockerSandbox
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.bash import BashTool
from max_ai.capabilities.tools.filesystem import ReadFileTool
from max_ai.core.harness.hook import HarnessLoopHook, HarnessToolHook
from max_ai.core.harness.permission import AgentPolicy, Judge, PermissionPolicy, UserPermissions
from max_ai.core.tool.dispatcher import ToolDispatcher
from max_ai.core.tool.registry import ToolRegistry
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


def chose(mode: PermissionMode) -> AgentPolicy:
    """The policy of an agent whose user chose ``mode``."""
    return AgentPolicy(permission=UserPermissions(mode=mode))


async def decided(mode: PermissionMode, command: str, *, server: Sure | None = None):
    """What a hook in ``mode`` answers for a bash command, with ``RULES`` and a sure judge."""
    judge = Judge("m", transport=httpx.MockTransport(server or Sure()))
    policy = AgentPolicy(permission=UserPermissions(mode=mode, **RULES))
    hook = HarnessToolHook(policy=policy, judge=judge)
    record = ToolCallRecord(id="c1", tool_name="bash", parameters={"command": command})
    return await hook.permission(BashTool(), record, ToolContext(RunContext(user_id="u", session_id="s")))


@pytest.mark.parametrize(
    ("command", "ask", "auto", "always"),
    [
        ("sudo ls", DENIED, DENIED, DENIED),  # denied by the policy
        ("cat .env", DENIED, DENIED, DENIED),  # a file of keys: never read, in any mode
        ("cat ../setting.json", DENIED, DENIED, DENIED),  # the settings too
        ("printenv", DENIED, DENIED, DENIED),
        ("wget http://x", DENIED, DENIED, DENIED),  # denied by the user
        ("pytest -q", ASKED, ASKED, RUN),  # the user's own ask
        ("git status --short", RUN, RUN, RUN),  # allowed
        ("ls -la", RUN, RUN, RUN),  # allowed by the policy: it only reads
        ("ls .env", RUN, RUN, RUN),  # it only shows the name
        ("make build", ASKED, RUN, RUN),  # no rule, and bash asks: the judge in auto
        ("rm notes.md", ASKED, RUN, RUN),  # deleting has no rule of its own: the mode decides
        ("git push --force", ASKED, RUN, RUN),
        ("python3 app.py", ASKED, ASKED, RUN),  # a file the judge cannot see is asked in auto
        ("python3 -c 'print(1)'", ASKED, RUN, RUN),  # code written in the command: the judge reads it
        ("echo $(date)", ASKED, RUN, RUN),
    ],
)
async def test_each_mode_does_this_with_what_the_rules_say(command, ask, auto, always):
    assert await decided(ASK, command) is ask
    assert await decided(AUTO, command) is auto
    assert await decided(ALWAYS, command) is always


async def test_the_judge_is_asked_only_in_auto():
    server = Sure()
    for mode in (ASK, ALWAYS):
        await decided(mode, "make build", server=server)
    assert server.calls == 0
    await decided(AUTO, "make build", server=server)
    assert server.calls == 1


async def test_auto_without_a_judge_asks_as_the_mode_ask_does():
    hook = HarnessToolHook(policy=chose(AUTO))
    assert hook.judge is None
    record = ToolCallRecord(id="c1", tool_name="bash", parameters={"command": "make build"})
    context = ToolContext(RunContext(user_id="u", session_id="s"))
    assert await hook.permission(BashTool(), record, context) is ASKED


async def test_a_file_of_keys_is_denied_in_always_approve_whatever_the_tool():
    hook = HarnessToolHook(policy=chose(ALWAYS))
    context = ToolContext(RunContext(user_id="u", session_id="s"))
    keys = ToolCallRecord(id="c1", tool_name="read_file", parameters={"path": ".env"})
    notes = ToolCallRecord(id="c2", tool_name="read_file", parameters={"path": "notes.md"})
    assert await hook.permission(ReadFileTool(), keys, context) is DENIED
    # The model is told why, and what to do instead.
    assert "it reads, copies or sends a file of keys" in (keys.approval_reason or "")
    assert "Do the task in a way that does not need it" in (keys.approval_reason or "")
    assert await hook.permission(ReadFileTool(), notes, context) is RUN


async def test_a_group_a_company_adds_is_denied_with_its_own_reason():
    added = "deny:\n  publishing:\n    why: it publishes to the outside\n    commands: ['^npm\\s+publish\\b']\n"
    hook = HarnessToolHook(policy=AgentPolicy(policy=added, permission=UserPermissions(mode=ALWAYS)))
    record = ToolCallRecord(id="c1", tool_name="bash", parameters={"command": "cd app && npm publish"})
    context = ToolContext(RunContext(user_id="u", session_id="s"))
    assert await hook.permission(BashTool(), record, context) is DENIED
    assert "the policy does not allow it: it publishes to the outside" in (record.approval_reason or "")


def test_a_user_who_chose_nothing_starts_in_ask_and_the_mode_of_the_policy_always_wins():
    assert HarnessToolHook().mode is ASK and AgentPolicy().mode is ASK
    # The user's own choice counts while the policy sets none.
    assert chose(AUTO).mode is AUTO
    # A policy that sets one gives it to every user, whatever they chose.
    forced = PermissionPolicy.load().model_copy(update={"mode": ALWAYS})
    assert AgentPolicy(policy=forced, permission=UserPermissions(mode=ASK)).mode is ALWAYS


def test_only_a_sandbox_that_isolates_says_so():
    assert DockerSandbox.isolated and not LocalSandbox.isolated


async def test_the_agent_gives_its_policy_to_the_hook_and_never_stores_it(tmp_path):
    from max_ai.agents import Agent
    from tests.middleware.fakes import FakeClient

    agent = Agent("a", "d", "i", FakeClient(), sandbox=LocalSandbox(str(tmp_path)), policy=chose(ALWAYS))
    ctx = RunContext(user_id="ana", session_id="s1")
    # What the user chose is theirs: it is not part of what is stored with the agent.
    assert agent.policy.mode is ALWAYS and "always-approve" not in agent.to_json(full=True)
    box = await agent._sandbox(ctx)
    hook = (await agent._dispatcher(await agent._registry(), box, ctx, HarnessLoopHook())).hook
    assert isinstance(hook, HarnessToolHook)
    assert hook.mode is ALWAYS
    assert hook.permissions.skills == []  # a local sandbox does not isolate: no script is trusted
    # The rules are the user's own object: nothing is read from the sandbox.
    assert hook.permissions.rules is agent.policy.permission
    await agent.close()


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
    hook = (await agent._dispatcher(await agent._registry(), box, ctx, HarnessLoopHook())).hook
    assert isinstance(hook, HarnessToolHook) and box is not None
    # Only the skill it was given, whatever else is in the folder.
    assert hook.permissions.skills == [str(box.layout.skills / "pdf")]
    await agent.close()


async def test_a_change_of_mode_reaches_the_turn_that_is_running():
    from max_ai.agents import Agent
    from tests.middleware.fakes import FakeClient

    agent = Agent("a", "d", "i", FakeClient(), policy=chose(ALWAYS))
    ctx = RunContext(user_id="ana", session_id="s1")
    dispatcher = await agent._dispatcher(await agent._registry(), None, ctx, HarnessLoopHook())
    # The host lowers it while the turn runs: the hook reads it at its next call.
    agent.policy.permission.mode = ASK
    assert isinstance(dispatcher.hook, HarnessToolHook) and dispatcher.hook.mode is ASK


async def test_the_model_is_told_why_the_rules_denied_a_call():
    policy = AgentPolicy(permission=UserPermissions(deny=["bash(wget*)"]))
    for command, why in (("sudo ls", "the policy does not allow it: it takes over"), ("wget http://x", "a rule of the user denies it")):
        record = ToolCallRecord(tool_name="bash", parameters={"command": command, "description": "d"})
        dispatcher = ToolDispatcher(ToolRegistry([BashTool()]), hook=HarnessToolHook(policy=policy), open_sandbox=never)
        result = await dispatcher.dispatch(record, RunContext(user_id="u", session_id="s"))
        assert f"Reason: {why}" in (result.error or "") and "nothing ran" in (result.error or "")


async def never():
    raise AssertionError("a denied call opens no sandbox")
