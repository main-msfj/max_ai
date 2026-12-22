"""How a bash command is read: nothing hides behind a comment, a quote or a heredoc."""

import pytest

from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.core.harness.permission import Action, Permissions
from max_ai.core.harness.permission.shell import ShellReader

# Each one runs what is in {run}, behind a command that never asks.
HIDDEN = [
    "cat <<<X\n{run}\nX",  # <<< gives a text: it is no heredoc
    "ls # <<X\n{run}\nX",  # a heredoc in a comment is none
    "ls # '\n{run}\n#'",  # nor is a quote a quote there
    "cat <<X\ntext\n X\nX\n{run}",  # a space before the name does not close it
    "cat <<X\ntext\\\nX\nX\n{run}",  # a line joined to the one before does not either
    "cat <<X\n$({run})\nX",  # the text of a heredoc builds commands
    "cat <<X\n`{run}`\nX",
    "ls $'\\'' ; {run} ; ls ''",  # here a backslash does count in a single quote
    "ls () ({run})\nls",  # a function with the name of a command
    "ls\\\n#x; {run}",  # the line goes on: # is in the middle of a word
    "ls $((1<<X))\n{run}\nX",  # << is a sum
    "((1<<X))\n{run}\nX",
    'ls "$(echo \')\'; {run})"',
    'ls "$(echo \'"\')$({run})\'"',
    "ls >f; >f {run}",  # a file named before the program
    "ls;\\\n {run}",
]


@pytest.mark.parametrize("hidden", HIDDEN)
def test_nothing_runs_hidden_behind_a_command_that_never_asks(hidden):
    rules = Permissions(rules={"allow": ["bash(cat:*)", "bash(ls:*)"]})
    # 1. Any command: the parts never allow it. 2. One of the policy: denied.
    assert rules.decide("bash", {"command": hidden.format(run="make x")}).action is Action.NONE
    assert rules.decide("bash", {"command": hidden.format(run="sudo x")}).action is Action.DENY
    assert not rules.can_be_kept("bash", {"command": hidden.format(run="sudo x")})


@pytest.mark.parametrize("hidden", HIDDEN)
async def test_those_commands_do_run_in_bash(hidden, tmp_path):
    # The list above is about real bash, not about how we think it reads.
    (tmp_path / "mark").write_text("#!/bin/bash\ntouch ran\n")
    (tmp_path / "mark").chmod(0o755)
    box = LocalSandbox(str(tmp_path))
    await box.execute_command(f"cd {tmp_path}; PATH=$PATH:{tmp_path}\n" + hidden.format(run="mark"), timeout=10)
    assert (tmp_path / "ran").exists()


@pytest.mark.parametrize(
    "command",
    [
        "ls -la # what is here", "cat <<'X'\n$(sudo x)\nX", "cat <<X | grep a\nit's text; sudo x\nX",
        "cat <<-X\n\ttext\n\tX\nls", "git commit -m 'a; b # c'", 'git commit -m "fix #3 (see it) & more"',
        "pytest \\\n  -q", "grep -rn '.*foo' src", 'grep "a|b" x | head -3', "ls | wc -l",
        "cd src && ls", "ls -la .e*", "cat .github/workflows/*.yml", 'cat "$HOME/x"',
        "mkdir -p a/{b,c}", 'ls "${HOME}"', "grep '^#' notes.md",
    ],
)
def test_the_everyday_commands_still_run_without_asking(command):
    assert Permissions().decide("bash", {"command": command}).action is Action.ALLOW


@pytest.mark.parametrize("command", ["cat .e''nv", 'cat ."env"', "cat .e\\nv", "head -1 .'env'"])
def test_quotes_in_the_middle_do_not_hide_a_file_of_keys(command):
    assert Permissions().decide("bash", {"command": command}).action is Action.DENY


@pytest.mark.parametrize("command", ["cat .e*", "cat .en?", "cat app/.[e]nv", "cat {.env,x}", "cat $'\\x2eenv'"])
def test_a_hidden_name_that_is_not_written_whole_is_asked(command):
    assert Permissions(rules={"allow": ["bash(cat:*)"]}).decide("bash", {"command": command}).action is Action.NONE


@pytest.mark.parametrize("command", [
    "bash <<'X'\nls\nsudo x\nX", "sh <<X\nsudo x\nX", "bash <<-X\n\tsudo x\n\tX", "bash <<<'sudo x'", 'bash <<< "ls; sudo x"',
    "cat <<X | bash\nsudo x\nX", "echo 'sudo x' | sh", "printf 'ls\\nsudo x' | bash", "echo -e 'ls\\nsudo x' | bash",
    "source /dev/stdin <<<'sudo x'", "eval 'ls; sudo x'", "eval sudo x", "timeout 5 bash <<X\nsudo x\nX",
    "$NONE sudo x", "${NONE} sudo x", "$(true) sudo x", "`true` sudo x", "A=1 $NONE $NONE sudo x",
])
def test_the_policy_reads_what_is_given_to_a_shell_and_what_follows_a_word_that_may_be_nothing(command):
    assert Permissions().decide("bash", {"command": command}).action is Action.DENY


@pytest.mark.parametrize("command", [
    "cat <<'X' > notes.md\nsudo x\nX", "git commit -F - <<'X'\nsudo is asked now\nX", "grep x <<<'sudo x'",
    "echo 'sudo x'", "echo 'use sudo x' | wc -l", "bash <<'X'\necho sudo\nX", "$PYTHON app.py", "bash build.sh",
])
def test_the_same_text_is_not_denied_when_no_shell_runs_it(command):
    assert Permissions().decide("bash", {"command": command}).action is not Action.DENY


def test_an_exact_rule_still_allows_what_the_user_saw():
    command = "(cd x && make) # <<X"
    assert Permissions(rules={"allow": [f"bash({command})"]}).decide("bash", {"command": command}).action is Action.ALLOW


def test_the_parts_leave_out_comments_and_the_text_of_heredocs():
    read = ShellReader.read("ls a # one\ncat <<'X' > f && wc f\ntext; more\nX\necho \"$(date; pwd)\"")
    assert read.parts == ["ls a", "cat  > f", "wc f", 'echo "$(date; pwd)"']
    assert read.nested == ["date", "pwd"]
