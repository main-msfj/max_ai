"""The judge: it only takes a question away from a bash command without a
rule, and anything that goes wrong asks the user as before."""

from __future__ import annotations

import json

import httpx
import pytest

from max_ai.base.tools import ToolContext
from max_ai.capabilities.tools.bash import BashTool
from max_ai.capabilities.tools.filesystem import WriteFileTool
from max_ai.core.harness.hook import HarnessToolHook
from max_ai.core.harness.permission import AgentPolicy, Judge, UserPermissions
from max_ai.core.messages import HARNESS_SOURCE, UserMessage
from max_ai.interface.cli.app import MaxAIApp
from max_ai.types.permission import PermissionMode
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord
from max_ai.types.tools import ToolApprovalMode


class Server:
    """Stands in for OpenRouter: answers with ``safe`` and keeps what it got."""

    def __init__(self, safe: float | None = 0.97, status: int = 200) -> None:
        self.safe, self.status, self.calls = safe, status, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(json.loads(request.content))
        if self.safe is None:
            raise httpx.ReadTimeout("slow")
        choice = "safe" if self.safe >= 0.5 else "ask"
        verdict = {"choice": choice, "probabilities": {"safe": self.safe, "ask": 1 - self.safe}}
        return httpx.Response(self.status, json={"answers": {"verdict": verdict}})


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv(Judge.API_KEY_ENV, "k")


def judge(server: Server) -> Judge:
    return Judge("typesafe/jev-1.16", transport=httpx.MockTransport(server))


def judged(server: Server, **given) -> HarnessToolHook:
    """A hook in the mode auto, the one where the judge works."""
    policy = AgentPolicy(permission=UserPermissions(mode=PermissionMode.AUTO, **given))
    return HarnessToolHook(judge=judge(server), policy=policy)


def bash(command: str, description: str = "Run the tests") -> ToolCallRecord:
    return ToolCallRecord(
        id="c1", tool_name="bash", parameters={"command": command, "description": description}
    )


def context() -> ToolContext:
    ctx = RunContext(user_id="u", session_id="s")
    ctx.messages.append(UserMessage(source="user", content="run the tests"))
    ctx.messages.append(UserMessage(source=HARNESS_SOURCE, content="[harness] a note"))
    return ToolContext(ctx)


async def ask(hook: HarnessToolHook, record: ToolCallRecord, tool=None):
    return await hook.permission(tool or BashTool(), record, context())


async def test_a_command_the_judge_is_sure_about_runs_without_asking():
    server = Server(0.97)
    record = bash("pytest -q")
    assert await ask(judged(server), record) is True
    assert record.approval_reason == "judge: safe (0.97)"
    # It got the user's own words, what the tool says of itself and the whole call.
    sent = server.calls[0]
    assert sent["model"] == "typesafe/jev-1.16"
    assert "run the tests" in sent["state"] and "[harness]" not in sent["state"]
    assert f"(its own claim):\nbash: {BashTool.DESCRIPTION}" in sent["state"]
    assert sent["state"].endswith('The call:\n{"command": "pytest -q", "description": "Run the tests"}')


async def test_a_command_the_judge_is_not_sure_about_asks_and_says_so():
    record = bash("pytest -q")
    assert await ask(judged(Server(0.6)), record) is None
    assert record.approval_reason == "judge: not sure (0.60)"
    card = MaxAIApp._approval_card(record).plain
    assert card.endswith("  IN   pytest -q\n\n  WHY  judge: not sure (0.60)")


@pytest.mark.parametrize("server", [Server(None), Server(0.97, status=500)])
async def test_a_judge_that_fails_asks_the_user(server):
    record = bash("pytest -q")
    assert await ask(judged(server), record) is None
    assert record.approval_reason == "judge: no answer"


async def test_an_answer_of_another_shape_is_no_verdict():
    assert Judge.read({"answers": {}}) is None
    assert Judge.read({"answers": {"verdict": {"choice": "ask", "probabilities": {"safe": 0.9}}}}) is None
    assert Judge.read({"answers": {"verdict": {"choice": "safe", "probabilities": {"safe": 7}}}}) is None


@pytest.mark.parametrize(
    ("rules", "command", "expected"),
    [
        ({"deny": ["bash(pytest*)"]}, "pytest -q", False),
        ({"ask": ["bash(pytest*)"]}, "pytest -q", None),
        ({}, "cat .env", False),  # a file of keys: never read, however safe it looks
        ({"allow": ["bash(pytest -q)"]}, "pytest -q", True),
    ],
)
async def test_the_judge_is_not_called_when_a_rule_decides(rules, command, expected):
    server = Server(0.99)
    hook = judged(server, **rules)
    assert await ask(hook, bash(command)) is expected
    assert server.calls == []


@pytest.mark.parametrize(
    "command",
    ["python3 clean.py", "bash build.sh", "timeout 5 python3 clean.py", "source setup.sh",
     "cd app && node server.js", "bash -c 'python3 clean.py'", "python3 -m pytest"],
)
async def test_a_file_given_to_an_interpreter_is_asked_without_calling_the_judge(command):
    # A script the model wrote: the command says nothing of what it does.
    server = Server(0.99)
    record = bash(command)
    assert await ask(judged(server), record) is None
    assert server.calls == [] and record.approval_reason is None


@pytest.mark.parametrize(
    "command",
    [
        "python3 -c 'print(1)'",  # code written in the command
        "python3 - <<'PY'\nimport os\nprint(os.listdir('.'))\nPY",
        "node -e 'x()'",
        "bash -c 'ls | wc -l'",
        "for f in *.py; do wc -l $f; done",  # loops and blocks
        "timeout 5 pytest -q",  # a command that only runs another
        "echo $(date)",  # a command built while it runs
        "rm -rf build",  # deleting: the judge says
    ],
)
async def test_code_written_in_the_command_reaches_the_judge_whole(command):
    server = Server(0.99)
    record = bash(command)
    assert await ask(judged(server), record) is True
    assert json.dumps(command)[1:-1] in server.calls[0]["state"]
    assert record.approval_reason == "judge: safe (0.99)"


async def test_the_judge_sees_any_tool_that_would_ask_and_none_that_is_auto_approved():
    server = Server(0.99)
    hook = judged(server)
    record = ToolCallRecord(id="c1", tool_name="write_file", parameters={"path": "a", "content": "x"})
    # As it is, write_file is auto-approved: it runs and the judge is not asked.
    assert await ask(hook, record, WriteFileTool()) is True
    assert server.calls == []
    # A tool that asks, and is not bash: the judge takes the question away.
    tool = WriteFileTool()
    tool.approval_mode = ToolApprovalMode.ASK_APPROVED
    assert await ask(hook, record, tool) is True
    assert record.approval_reason == "judge: safe (0.99)"
    assert f"write_file: {tool.description}" in server.calls[0]["state"]


async def test_without_a_key_nothing_is_sent(monkeypatch):
    server = Server(0.99)
    monkeypatch.delenv(Judge.API_KEY_ENV)
    assert await ask(judged(server), bash("pytest -q")) is None
    assert server.calls == []


async def test_a_long_call_is_judged_whole_and_one_too_long_asks_the_user():
    server = Server(0.99)
    # 1. Longer than what the request and the description are cut at: it goes whole.
    record = bash("echo " + "a" * Judge.MAX_CHARS * 3 + " && rm -rf old")
    assert await ask(judged(server), record) is True
    assert server.calls[0]["state"].endswith('rm -rf old", "description": "Run the tests"}')
    # 2. More than the judge is given: nothing is sent, the user is asked and told why.
    record = bash("echo " + "a" * Judge.MAX_CALL_CHARS)
    assert await ask(judged(server), record) is None
    assert len(server.calls) == 1
    assert record.approval_reason == Judge.TOO_LONG.format(limit=Judge.MAX_CALL_CHARS)


def test_the_judge_reads_a_call_of_any_tool():
    state = Judge("m").state("find the news", "exa__search", "Search the web.", {"query": "día"})
    assert "exa__search: Search the web." in state and state.endswith('The call:\n{"query": "día"}')
    assert "(nothing)" in Judge("m").state("", "t", "", {})


async def test_there_is_no_judge_until_the_settings_name_a_model(monkeypatch):
    from max_ai.config import setting

    # Whatever the .env of this machine says, the test starts without a model.
    monkeypatch.setattr(setting, "harness_judge_model", "")
    assert HarnessToolHook().judge is None
    monkeypatch.setattr(setting, "harness_judge_model", "typesafe/jev-1.16")
    monkeypatch.setattr(setting, "harness_judge_min_safe", 0.8)
    made = HarnessToolHook().judge
    assert made is not None and made.model == "typesafe/jev-1.16" and made.min_safe == 0.8
