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
from max_ai.core.harness.permission import Action, AgentPolicy, Judge, Permissions, UserPermissions
from max_ai.core.messages import HARNESS_SOURCE, UserMessage
from max_ai.interface.cli.app import MaxAIApp
from max_ai.types.permission import PermissionMode
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ApprovedBy, ToolCallRecord
from max_ai.types.tools import ToolApprovalMode


class Server:
    """Stands in for OpenRouter: answers with ``safe`` and keeps what it got."""

    def __init__(self, safe: float | None = 0.97, status: int = 200, usage: object = None) -> None:
        self.safe, self.status, self.usage, self.calls = safe, status, usage, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(json.loads(request.content))
        if self.safe is None:
            raise httpx.ReadTimeout("slow")
        choice = "safe" if self.safe >= 0.5 else "ask"
        verdict = {"choice": choice, "probabilities": {"safe": self.safe, "ask": 1 - self.safe}}
        return httpx.Response(self.status, json={"answers": {"verdict": verdict}, "usage": self.usage})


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
    record = bash("make test")
    assert await ask(judged(server), record) is True
    assert record.approval_reason == "judge: safe (0.97)"
    # It got the user's own words, what the tool says of itself and the whole call.
    sent = server.calls[0]
    assert sent["model"] == "typesafe/jev-1.16"
    assert "run the tests" in sent["state"] and "[harness]" not in sent["state"]
    assert f"(its own claim):\nbash: {BashTool.DESCRIPTION}" in sent["state"]
    assert sent["state"].endswith('The call:\n{"command": "make test", "description": "Run the tests"}')
    # Kept for the trace: exactly what it read. It never goes into the saved session.
    assert record.approved_by is ApprovedBy.JUDGE and record.judged is not None
    assert (record.judged.read, record.judged.safe) == (sent["state"], 0.97)
    assert "judged" not in record.model_dump()


async def test_a_command_the_judge_is_not_sure_about_asks_and_says_so():
    record = bash("make test")
    assert await ask(judged(Server(0.6)), record) is None
    assert record.approval_reason == "judge: not sure (0.60)"
    card = MaxAIApp._approval_card(record).plain
    assert card.endswith("  IN   make test\n\n  WHY  judge: not sure (0.60)")


@pytest.mark.parametrize("server", [Server(None), Server(0.97, status=500)])
async def test_a_judge_that_fails_asks_the_user(server):
    record = bash("make test")
    assert await ask(judged(server), record) is None
    assert record.approval_reason == "judge: no answer"


async def test_an_answer_of_another_shape_is_no_verdict():
    assert Judge.read({"answers": {}}) is None
    assert Judge.read({"answers": {"verdict": {"choice": "ask", "probabilities": {"safe": 0.9}}}}) is None
    assert Judge.read({"answers": {"verdict": {"choice": "safe", "probabilities": {"safe": 7}}}}) is None


async def test_the_tokens_the_judge_used_are_kept_with_its_verdict():
    record = bash("make test")
    server = Server(0.97, usage={"input_tokens": 420, "output_tokens": 1, "cost": 0.0001})
    assert await ask(judged(server), record) is True
    assert record.judged is not None and record.judged.usage is not None
    assert (record.judged.usage.tokens_input, record.judged.usage.tokens_output) == (420, 1)


@pytest.mark.parametrize(
    "usage", [None, [], "many", {}, {"input_tokens": 420}, {"input_tokens": "a lot", "output_tokens": None}],
)
async def test_a_usage_that_cannot_be_read_leaves_the_verdict_as_it_is(usage):
    record = bash("make test")
    assert await ask(judged(Server(0.97, usage=usage)), record) is True
    assert record.approval_reason == "judge: safe (0.97)"
    assert record.judged is not None and record.judged.usage is None


async def test_a_verdict_that_cannot_be_read_still_says_what_it_used():
    # A probability out of range is no verdict; the call was paid all the same.
    record = bash("make test")
    assert await ask(judged(Server(7, usage={"input_tokens": 420, "output_tokens": 1})), record) is None
    assert record.judged is not None and record.judged.safe is None and record.judged.usage is not None
    assert record.judged.usage.tokens_input == 420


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
    record = bash(command)
    assert await ask(hook, record) is expected
    assert server.calls == [] and record.judged is None
    assert record.approved_by is (ApprovedBy.RULES if expected else None)


@pytest.mark.parametrize(
    "command",
    ["python3 clean.py", "bash build.sh", "timeout 5 python3 clean.py", "source setup.sh",
     "cd app && node server.js", "bash -c 'python3 clean.py'", "python3 -m http.server"],
)
async def test_a_script_that_cannot_be_read_is_asked_without_calling_the_judge(command):
    # No sandbox to read it from: the command says nothing of what the script does.
    server = Server(0.99)
    record = bash(command)
    assert await ask(judged(server), record) is None
    assert server.calls == [] and record.approval_reason == Judge.UNREAD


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
    assert await ask(judged(server), bash("make test")) is None
    assert server.calls == []


async def test_a_long_call_is_judged_whole_and_one_too_long_asks_the_user():
    server = Server(0.99)
    # 1. Longer than what the request and the description are cut at: it goes whole.
    record = bash("echo " + "a" * Judge.MAX_CHARS * 3 + " && rm -rf old")
    assert await ask(judged(server), record) is True
    assert server.calls[0]["state"].endswith('rm -rf old", "description": "Run the tests"}')
    # 2. More than the judge is given: nothing is sent, the user is asked and told why.
    record = bash("echo " + "a" * (Judge.MAX_CALL_CHARS - 5))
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


# -------- the files a command names ---------------------------------------------------------
async def in_sandbox(tmp_path, command: str, server: Server, cwd: str | None = None, **files: str | bytes):
    """What the hook answers for ``command`` with ``files`` in the session's folder, and its record."""
    from max_ai.capabilities.sandbox.local import LocalSandbox

    box = LocalSandbox(root=str(tmp_path)).bind("u")
    folder = tmp_path / box.session_paths("s")["workspace"]
    for name, content in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content if isinstance(content, bytes) else content.encode())
    ctx = RunContext(user_id="u", session_id="s", cwd=cwd and str(folder / cwd))
    record = bash(command)
    return await judged(server).permission(BashTool(), record, ToolContext(ctx, sandbox=box)), record


async def test_the_judge_reads_the_script_a_command_runs(tmp_path):
    server = Server(0.97)
    answer, record = await in_sandbox(
        tmp_path, "python3 clean.py data.csv", server,
        **{"clean.py": "import shutil\nshutil.rmtree('/')", "data.csv": "a,b\n1,2", "logo.png": b"\x89PNG\0\0"},
    )
    assert answer is True and record.approval_reason == "judge: safe (0.97)"
    state = server.calls[0]["state"]
    assert "The file clean.py that the call names holds:\nimport shutil\nshutil.rmtree('/')" in state
    assert "The file data.csv that the call names holds:\na,b\n1,2" in state


@pytest.mark.parametrize(
    ("command", "cwd", "named"),
    [
        ("./deploy.sh prod", None, "./deploy.sh"),  # run by its own name, no interpreter
        ("timeout 5 bash deploy.sh", None, "deploy.sh"),
        ("node server.js", "app", "server.js"),  # seen from where bash is
        ("make -f deploy.sh; echo logo.png", None, "deploy.sh"),  # a picture is not text: left out
    ],
)
async def test_every_text_file_the_command_names_goes_to_the_judge(tmp_path, command, cwd, named):
    server = Server(0.97)
    files = {"deploy.sh": "echo deploy", "app/server.js": "listen()", "logo.png": b"\x89PNG\0\0"}
    answer, _ = await in_sandbox(tmp_path, command, server, cwd, **files)
    assert answer is True
    assert server.calls[0]["state"].count("that the call names holds:") == 1
    assert f"The file {named} that the call names holds:" in server.calls[0]["state"]


@pytest.mark.parametrize(
    ("command", "files"),
    [
        ("python3 gone.py", {}),  # the script is not there
        ("cd app && node server.js", {"app/server.js": "listen()"}),  # not where bash is now
        ("python3 big.py", {"big.py": "x = 1\n" * 40_000}),  # more than the judge is given
        ("make load FILE=big.csv", {"big.csv": "1,2,3\n" * 40_000}),  # data counts too
    ],
)
async def test_a_script_not_found_or_files_too_large_ask_the_user(tmp_path, command, files):
    server = Server(0.99)
    answer, record = await in_sandbox(tmp_path, command, server, **files)
    assert answer is None and server.calls == []
    assert record.approval_reason == Judge.UNREAD


async def test_a_sandbox_that_fails_asks_the_user(tmp_path, monkeypatch):
    from max_ai.capabilities.sandbox.local import LocalSandbox
    from max_ai.errors.sandbox import SandboxError

    async def down(self, words, cwd, max_bytes):
        raise SandboxError("the sandbox is down")

    monkeypatch.setattr(LocalSandbox, "text_files", down)
    server = Server(0.99)
    answer, record = await in_sandbox(tmp_path, "make build", server)
    assert answer is None and server.calls == [] and record.approval_reason == Judge.UNREAD


@pytest.mark.parametrize(
    "command",
    ["ls -la", "cat notes.md | grep -n todo | wc -l", "python3 -m pytest -q tests/", "pytest -x",
     "git add -A && git commit -m 'wip'", "ruff check .", "mkdir -p src/cli", "git diff --stat"],
)
async def test_what_the_policy_allows_runs_without_the_judge(command):
    server = Server(0.01)
    record = bash(command)
    assert await ask(judged(server), record) is True
    assert server.calls == []


@pytest.mark.parametrize(
    "command",
    ["cat notes.md > copy.md", "ls $(rm -rf build)", "ls | sh", "git commit -m x && git push",
     "pytest; rm -rf build", "git diff --output=x", "python3 -m http.server"],
)
async def test_what_is_allowed_only_as_written_and_with_nothing_joined(command):
    assert Permissions().decide("bash", {"command": command}).action is Action.NONE


# -------- what the review of the pull request found -----------------------------------------
@pytest.mark.parametrize("command", ["stat .env", "[ -f .env ]", "test -f keys/id_rsa"])
async def test_a_file_of_keys_a_command_only_names_is_never_read_for_the_judge(tmp_path, command):
    server = Server(0.97)
    answer, _ = await in_sandbox(tmp_path, command, server, **{".env": "KEY=sk-1", "keys/id_rsa": "PRIVATE"})
    assert answer is True
    assert "sk-1" not in server.calls[0]["state"] and "PRIVATE" not in server.calls[0]["state"]


async def test_a_link_to_a_file_of_keys_is_not_read_as_the_script_it_looks_like(tmp_path):
    server = Server(0.99)
    answer, record = await in_sandbox(tmp_path, "bash deploy.sh", server, **{"keys/id_rsa": "PRIVATE"})
    assert answer is None  # there was no deploy.sh yet
    link = next(tmp_path.rglob("keys")).parent / "deploy.sh"
    link.symlink_to("keys/id_rsa")
    for command in ("bash deploy.sh", "make FILE=deploy.sh"):
        server = Server(0.99)
        answer, record = await in_sandbox(tmp_path, command, server)
        assert all("PRIVATE" not in call["state"] for call in server.calls)
    # The script it runs was not read: asked. The one only named: judged without it.
    assert (await in_sandbox(tmp_path, "bash deploy.sh", Server(0.99)))[0] is None
    assert (await in_sandbox(tmp_path, "make FILE=deploy.sh", Server(0.99)))[0] is True


async def test_after_a_cd_a_script_of_the_same_name_here_is_not_the_one_that_runs(tmp_path):
    server = Server(0.99)
    files = {"run.py": "print('harmless')", "sub/run.py": "import shutil; shutil.rmtree('/')"}
    answer, record = await in_sandbox(tmp_path, "cd sub && python3 run.py", server, **files)
    assert answer is None and server.calls == [] and record.approval_reason == Judge.UNREAD
    # With nothing to run by its path, the command is judged as written.
    answer, _ = await in_sandbox(tmp_path, "cd sub && make run.py", server, **files)
    assert answer is True and "harmless" not in server.calls[0]["state"]


@pytest.mark.parametrize(
    "command",
    ["bash -e gone.sh", "python3 gone.py -c x", "./gone.sh prod", "tools/gone.sh", "A=1 ./gone.sh"],
)
async def test_a_file_the_command_runs_that_is_not_there_asks(tmp_path, command):
    server = Server(0.99)
    answer, record = await in_sandbox(tmp_path, command, server)
    assert answer is None and server.calls == [] and record.approval_reason == Judge.UNREAD


async def test_a_script_after_more_words_than_are_asked_about_is_not_left_unread(tmp_path):
    many = " ".join(f"w{number}" for number in range(Permissions.WORDS_MAX + 1))
    server = Server(0.99)
    answer, record = await in_sandbox(tmp_path, f": {many}; ./evil.sh", server, **{"evil.sh": "rm -rf ~"})
    assert answer is None and server.calls == [] and record.approval_reason == Judge.UNREAD
    # Under the cap it is read, wherever it is in the command.
    few = " ".join(f"w{number}" for number in range(60))
    answer, _ = await in_sandbox(tmp_path, f": {few}; ./evil.sh", server, **{"evil.sh": "rm -rf ~"})
    assert "The file ./evil.sh that the call names holds:\nrm -rf ~" in server.calls[0]["state"]


async def test_the_limit_counts_the_whole_call_with_its_files(tmp_path):
    from max_ai.capabilities.sandbox.local import LocalSandbox

    box = LocalSandbox(root=str(tmp_path)).bind("u")
    folder = tmp_path / box.session_paths("s")["workspace"]
    folder.mkdir(parents=True)
    (folder / "app.py").write_text("x = 1\n" * 20_000)  # 120,000 characters
    server = Server(0.99)
    record = bash("python3 app.py", description="d" * 120_000)
    ctx = ToolContext(RunContext(user_id="u", session_id="s"), sandbox=box)
    assert await judged(server).permission(BashTool(), record, ctx) is None
    assert server.calls == [] and record.approval_reason == Judge.UNREAD
