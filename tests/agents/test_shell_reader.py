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
    "cat <<XY\nX\\\nY\n{run}\nXY",  # but the two joined may be the name that closes it
    "cat <<-XY\n\tX\\\nY\n{run}\nXY",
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
    "ls; A=1 2>/dev/null {run}",
    'ls; >"a b" {run}',
    "ls; > f {run}",
    "((1<<X))\nA=1 >&f {run}\nX",
    "ls; >|f {run}",
    "ls; &>f {run}",
    "ls; A=1 >f B=2 <f {run}",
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
    "bash <<<\"bash <<<'sudo x'\"", "echo \"echo 'sudo x' | sh\" | sh", "eval \"sh <<<'sudo x'\"",  # one inside another
    "bash <<A\nbash <<B\nsudo x\nB\nA", "bash -c \"bash <<<'sudo x'\"",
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


def test_the_users_own_deny_reads_what_is_given_to_a_shell_too():
    rules = Permissions(rules={"deny": ["bash(rm:*)"]})
    for command in ("sh <<<'rm -rf x'", "bash <<'X'\nrm -rf x\nX", "A=1 >f rm x", "timeout 5 rm x"):
        assert rules.decide("bash", {"command": command}).action is Action.DENY, command


def test_shells_one_inside_another_without_end_are_denied_and_take_no_time():
    command = "sudo x"
    for _ in range(12):
        command = "eval " + command
    assert Permissions().decide("bash", {"command": command}).action is Action.DENY
    assert Permissions().decide("bash", {"command": "eval " * 40 + "ls"}).action is Action.DENY


def test_always_keeps_the_exact_command_of_a_name_with_a_wildcard():
    asked = {"command": "cat .e*"}
    rules = Permissions(rules={"allow": Permissions().rules_for("bash", asked)})
    assert rules.rules.allow == ["bash(cat .e*)"]
    assert rules.decide("bash", asked).action is Action.ALLOW


def test_an_exact_rule_still_allows_what_the_user_saw():
    command = "(cd x && make) # <<X"
    assert Permissions(rules={"allow": [f"bash({command})"]}).decide("bash", {"command": command}).action is Action.ALLOW


def test_the_parts_leave_out_comments_and_the_text_of_heredocs():
    read = ShellReader.read("ls a # one\ncat <<'X' > f && wc f\ntext; more\nX\necho \"$(date; pwd)\"")
    assert read.parts == ["ls a", "cat  > f", "wc f", 'echo "$(date; pwd)"']
    assert read.nested == ["date", "pwd"]
