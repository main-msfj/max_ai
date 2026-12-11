"""read_file reads code, notebooks and PDFs from the session's folders, in parts."""

import importlib.util
import json
import os

import pytest

from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.filesystem import ReadFileTool
from max_ai.core.tool import ToolDispatcher, ToolHook, ToolRegistry
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord

CTX: list[RunContext] = []  # the conversation of the test in course


@pytest.fixture(autouse=True)
def ctx():
    CTX[:] = [RunContext(user_id="user-1", session_id="s1")]
    return CTX[0]


@pytest.fixture
async def sandbox(tmp_path):
    """A user's sandbox; session ``s1`` has a few files, session ``s2`` a secret."""
    bound = LocalSandbox(root=str(tmp_path)).bind("user-1")
    await bound.prepare()
    await bound.upload_file("s1", "app.py", b"import os\n\nprint(os.getcwd())\n")
    await bound.upload_file("s1", "src/index.js", b"console.log('hi')\n")
    await bound.upload_file("s1", "long.txt", "".join(f"line {n}\n" for n in range(1, 31)).encode())
    await bound.upload_file("s1", "photo.bin", b"\x89PNG\x00\x00binary")
    await bound.upload_file("s1", "big.txt", b"result", temporary=True)
    await bound.upload_file("s2", "secret.txt", b"another session")
    (tmp_path / "host.txt").write_text("outside the sandbox folders")
    return bound


async def read(sandbox, loaded=(), max_lines=250, max_chars=8_000, **parameters):
    record = ToolCallRecord(tool_name="read_file", parameters=parameters)
    ctx = CTX[0]
    hook = ToolHook()
    hook.max_result_chars = max_chars  # what the tool learns from its ToolContext
    tools = ToolRegistry([ReadFileTool(max_lines=max_lines)])
    dispatcher = ToolDispatcher(tools, sandbox, hook=hook, skills=loaded)
    return await dispatcher.dispatch(record, ctx)


async def test_code_comes_back_with_its_line_numbers(sandbox):
    result = await read(sandbox, path="app.py")
    assert result.success
    assert result.result == "     1\timport os\n     2\t\n     3\tprint(os.getcwd())"
    assert (await read(sandbox, path="src/index.js")).result.endswith("console.log('hi')")


async def test_a_long_file_is_read_in_parts(sandbox):
    result = await read(sandbox, path="long.txt", offset=11, limit=5)
    lines = result.result.splitlines()
    assert lines[0] == "    11\tline 11" and lines[4] == "    15\tline 15"
    assert lines[5] == "[lines 11-15 of 30; continue with offset=16]"
    assert (await read(sandbox, path="long.txt", offset=99)).result == "long.txt has 30 lines."


async def test_a_read_stops_at_the_lines_allowed(sandbox):
    result = await read(sandbox, max_lines=10, path="long.txt", limit=50)
    lines = result.result.splitlines()
    assert lines[-2] == "    10\tline 10"
    assert lines[-1] == "[lines 1-10 of 30; continue with offset=11]"


async def test_a_read_stops_on_a_whole_line_when_the_characters_are_full(sandbox):
    wide = "".join(f"{'x' * 99}\n" for _ in range(100)).encode()  # 100 lines of 99
    await sandbox.upload_file("s1", "wide.txt", wide)
    # 600 characters, 100 kept for the footer: 4 lines of 6 + 1 + 99 + 1 = 107.
    result = await read(sandbox, max_chars=600, path="wide.txt")
    lines = result.result.splitlines()
    assert len(lines) == 5 and lines[3].startswith("     4\t")
    assert lines[-1] == "[lines 1-4 of 100; continue with offset=5]"
    assert len(result.result) <= 600


async def test_a_read_is_never_longer_than_the_result_allowed(sandbox):
    wide = "".join(f"{'y' * 3000}\n" for _ in range(50)).encode()
    await sandbox.upload_file("s1", "wider.txt", wide)
    for start in (1, 7, 49):
        result = await read(sandbox, max_chars=5_760, path="wider.txt", offset=start)
        assert result.success and len(result.result) <= 5_760
        assert f"continue with offset={start + 2}" in result.result or start == 49


async def test_an_absolute_path_inside_the_session_folders_works(sandbox):
    tmp = sandbox.session_paths("s1")["tmp"]
    assert (await read(sandbox, path=f"{tmp}/big.txt")).result.endswith("result")


async def test_a_notebook_is_read_cell_by_cell(sandbox):
    cells = [
        {"cell_type": "markdown", "source": ["# Sales\n", "By quarter."]},
        {"cell_type": "code", "source": ["print(1 + 1)"],
         "outputs": [{"output_type": "stream", "text": ["2\n"]}]},
    ]
    await sandbox.upload_file("s1", "report.ipynb", json.dumps({"cells": cells}).encode())
    result = await read(sandbox, path="report.ipynb")
    assert [line.split("\t", 1)[1] for line in result.result.splitlines()] == [
        "--- cell 1 (markdown) ---", "# Sales", "By quarter.",
        "--- cell 2 (code) ---", "print(1 + 1)", "[output]", "2",
    ]


async def test_a_pdf_says_what_it_needs_when_pypdf_is_missing(sandbox):
    if importlib.util.find_spec("pypdf") is not None:
        pytest.skip("pypdf is installed here")
    await sandbox.upload_file("s1", "paper.pdf", b"%PDF-1.4\n")
    result = await read(sandbox, path="paper.pdf")
    assert not result.success and "needs the pypdf package" in result.error


@pytest.mark.parametrize(
    "path, reason",
    [
        ("missing.py", "does not exist"),
        ("src", "is a folder"),
        ("photo.bin", "not a text file"),
        ("../s2/secret.txt", "outside the folders"),
        ("../../../host.txt", "outside the folders"),
        ("/etc/passwd", "outside the folders"),
    ],
)
async def test_what_cannot_be_read_says_why(sandbox, path, reason):
    result = await read(sandbox, path=path)
    assert not result.success and reason in result.error


async def test_a_link_pointing_outside_is_refused(sandbox, tmp_path):
    os.symlink(tmp_path / "host.txt", f"{sandbox.session_paths('s1')['workspace']}/shortcut.txt")
    result = await read(sandbox, path="shortcut.txt")
    assert not result.success and "outside the folders" in result.error


async def test_only_the_files_of_a_loaded_skill_are_read(sandbox):
    from pathlib import Path

    for name in ("pdf", "other"):
        Path(sandbox.layout.skills / name).mkdir()
        Path(sandbox.layout.skills / name / "SKILL.md").write_text(f"how to {name}\n")
    mine, theirs = (f"{sandbox.layout.skills}/{name}/SKILL.md" for name in ("pdf", "other"))
    # The agent was given pdf: its files open, the other skill's do not.
    assert "how to pdf" in (await read(sandbox, loaded=("pdf",), path=mine)).result
    assert not (await read(sandbox, loaded=("pdf",), path=theirs)).success
    # A link in the workspace that points at the other skill is followed and refused.
    link = Path((sandbox.session_paths("s1"))["workspace"]) / "link.md"
    link.symlink_to(theirs)
    assert not (await read(sandbox, loaded=("pdf",), path="link.md")).success
    # Without skills, nothing in the folder is read.
    assert not (await read(sandbox, path=mine)).success


async def test_a_first_line_wider_than_the_room_is_cut_to_fit(sandbox):
    await sandbox.upload_file("s1", "wide.txt", ("x" * 3_000 + "\nnext\n").encode())
    result = await read(sandbox, path="wide.txt", max_chars=600)
    assert len(result.result) <= 600 and "continue with offset=2" in result.result
