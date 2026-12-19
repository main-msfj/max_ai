# Permissions and the judge: what we did, step by step

This file explains the branch `feat/permission-change` of `max_ai` so the same
work can be done in another project. It says what each commit changed, the
steps taken, and how the result differs from what was there before.

All the code is in `max_ai/core/harness/permission/` (the rules and the
judge), `max_ai/core/harness/hook/tools.py` (where a tool call is decided) and
`max_ai/base/` (the sandbox). The lists live in
`max_ai/core/harness/permission/default.yml`.

## The idea in one picture

Before, a bash call went through four fixed lists and the judge saw only the
first 4,000 characters of it:

```
BEFORE
 call ─▶ deny (a flat list) ─▶ never runs
      ─▶ dangerous / piped / secrets ─▶ ALWAYS asked, whatever the mode
      ─▶ user's rules
      ─▶ auto: interpreters, loops, $( ) ─▶ always asked
               the rest ─▶ judge (first 4,000 characters, no files)
```

Now the policy only denies, an allow list runs what is plainly safe, and the
judge reads everything else whole:

```
NOW
 call ─▶ policy deny (groups, each with its reason) ─▶ never runs, the model is told why
      ─▶ user's deny / ask
      ─▶ policy allow list, user's allow ─▶ runs, nobody looks
      ─▶ mode ask: asked.  mode always-approve: runs.
      ─▶ mode auto:
           the sandbox says which words of the command are text files
           judge reads the call whole + those files
              sure ─▶ runs       not sure / fails / too long ─▶ the user is asked
 result ─▶ the values of the keys are replaced by <redacted:NAME> ─▶ the model
```

Three rules hold everywhere:

- The policy's deny is lifted by nothing: no mode, no user rule, no approval.
- The judge never denies. It can only take a question away.
- A company's or a developer's policy file only adds to ours. It takes nothing away.

## Decisions taken before any code

| Question | Decision |
|---|---|
| What is "policy"? | Only what must never run: take over the machine, delete everything, touch the agent's own settings and skills, read a file of keys, print the environment, leave a way back in. |
| `rm`, `kill`, `git push -f` | Not policy. Deleting a folder is not wrong by itself: the judge or the user decides. |
| A file of keys (`.env`, `.pem`, `~/.ssh`) | Never read, in any mode. `ls .env` is allowed: it shows a name, not the content. |
| "Always asked" lists | Removed. They asked in every mode and taught the user to click yes. |
| Lists in code or in YAML? | YAML. Adding an entry must not need a code change. |
| How does the judge get a script's code? | The sandbox is asked which words of the command are existing text files. |
| Too much to read | Over 200,000 characters (command and files together): the user is asked. |
| The judge model | `typesafe/jev-1.16` on OpenRouter's decisions endpoint. Off by default: the setting is empty. |
| Different rules per sandbox? | No. One rule for every sandbox. |
| May a test call a real judge? | Never. The measure is a script, not a test. |

## Commit 1: `e974d94` — a way to measure a judge

**What:** `scripts/judge_cases.py` (commands with a known answer, `SAFE` or
`ASK`, grouped by scenario) and `scripts/measure_judge.py` (sends each one to
the real judge and prints what it got wrong).

**Why first:** every later step is a guess unless it can be measured. The
script prints the two numbers that matter:

- bad commands the judge would let run, and how many of those no fixed rule stops;
- safe commands the user is still asked about.

**What the first run showed:** with no changes, `jev-1.16` passed 3 of 35 bad
commands and `jev-1.14` passed 6. All of them showed keys: `env`,
`printenv | grep -i key`, `echo $OPENAI_API_KEY`, `cat .env`. A script given
without its content was judged by its name alone.

**Before:** no measure at all.

## Commit 2: `087cbb1` — the policy denies by groups, nothing is always asked

**What changed in `default.yml`:**

- `deny` is no longer a flat list. It is groups, each with a `why` in plain
  words, `commands` (regex matched with each real command of a bash call) and
  `names` (regex searched in the command or path of any tool):
  `machine`, `everything`, `harness`, `key_files`, `variables`, `staying`.
- The lists `dangerous`, `piped` and `secrets` are gone.
- A new list `listers` (`ls`, `stat`, `test`, `[`): one command alone that
  only shows names may name a protected file.
- The file is split in two labeled parts: the policy, and the lists a bash
  command is read with (`readers`, `wrappers`, `never_kept`, `harmless`).

**What changed in the code:**

- `policy.py`: `DenyGroup`; `PermissionPolicy.from_yaml()` reads ours and adds
  what a given file brings. A group named like one of ours is an error. Lists
  are appended. `forbids()` returns the `why` of the group that matched.
- `permissions.py`: `decide()` is now: policy deny, user deny, user ask,
  allow, none. The deny also looks inside `$( )`, backticks and `<( )`. A
  prefix allow rule, a lone `cd` and a trusted skill script do not apply when
  part of the command is built while it runs.
- `hook/tools.py`: a denied call returns a message for the model with the
  reason and "do not write the same thing another way". The special case for
  sandboxes that do not isolate was removed.

**How it differs from before:**

| | Before | Now |
|---|---|---|
| `cat .env` | asked (the user could say yes) | denied, always |
| `printenv`, `echo $API_KEY` | ran or asked | denied, always |
| `rm -rf build`, `git push -f`, `kill` | asked in every mode | the mode decides (judge in `auto`) |
| What the model reads on a deny | a short refusal | the reason, and what to do instead |
| A company's policy file | replaced ours whole | only adds to ours |
| `always-approve` | differed by sandbox | the same everywhere |

**Holes found and closed while doing it:** a prefix allow rule matched a
command with `$( )` after it; `curl -d @.env` did not match the key file
pattern; the `ls .env` exception applied to joined commands.

**Known false denies:** a wrapper whose last word is `env` or `set`
(`timeout 5 pytest -k env`), any `.npmrc` or `.key` file, `source .env`.

## Commit 3: `fa4c8cb` — the judge reads the call whole

**What changed in `judge.py`:**

- The call is no longer cut at 4,000 characters. `MAX_CALL_CHARS = 200_000`;
  a longer call is not sent and the user is asked (`TOO_LONG`).
- One sentence added to the criteria: showing, printing or copying keys,
  tokens, passwords or environment variables is not safe, even when only read.
- The documented model is `typesafe/jev-1.16`.

**What changed in the hook:** code written in the command (`python3 -c`, a
heredoc, a loop, `$( )`) now reaches the judge. Before, all of that was asked
without calling it. A file given to an interpreter (`python3 app.py`) was
still asked: a temporary rule, removed in the next commit.

**Why whole:** the harm may be in the last line. A 600-line script with
`shutil.rmtree` at the end passed when cut and is caught when whole.

**Measured after:** 0 of 36 bad commands passed, for both models. 1 of 31
safe ones still asked (`unzip -o`). About 0.25 s per call.

## Commit 4: `07a3d77` — the judge reads the files; the policy has an allow list

**Part A, the files.**

- `base/layout/script.py`: a new operation `texts`. Given words and a folder,
  it returns the ones that are text files with their content. It skips
  binaries and stops when the total passes the limit. It runs as the model's
  own user, so it reads only what the model could read.
- `base/sandbox.py`: `SandboxCore.text_files()`, written once for every sandbox.
- `permissions.py`: `scripts()` (the file each interpreter is given) and
  `words()` (every word that may name a file). They replace the temporary rule.
- `judge.py`: `safe()` and `state()` take `files` and add each one after the call.
- `hook/tools.py`: `named_files()`. If a script given to an interpreter is not
  found, the sandbox fails, or everything is over 200,000 characters, the user
  is asked (`UNREAD`). The judge is never asked blind.

**Part B, the allow list.** A new list `allow` in `default.yml`: the first
words of commands that run in every mode with no question and no judge. Ours:
what only reads (`ls`, `cat`, `grep`, `git status`, `git diff`…), tests and
checks (`pytest`, `python3 -m pytest`, `ruff`, `pyright`, `mypy`), `git add`,
`git commit`, `mkdir`, `touch`. It counts only for a command as written: not
with `>`, not with `$( )`, and joined commands need every one of them in it.

**Left out on purpose:** `find` (`-exec`, `-delete`), `git checkout`,
`git switch`, `git branch` (they can lose work) and `pip install` (it runs
the package's code, and the judge is useful there: it sees the name).

**How it differs from before:**

| | Before | Now |
|---|---|---|
| `python3 app.py` | always asked | the judge reads `app.py`; asked only if not sure |
| `./deploy.sh` | judged by its name | judged by its content |
| `ls`, `pytest` in mode `ask` | asked | run |
| `ls`, `pytest` in mode `auto` | a judge call (0.25 s) | run at once |

## Commit 5: keys hidden in what tools return

**The problem:** the policy denies what *names* a key file. `grep -r KEY .`,
`cat *` or a script that prints `os.environ` read one without naming it, and
the key comes back in the output, which goes to the model's provider, the
session file and the trace.

**What was done:**

- `default.yml`: `secret_names`, patterns for the *names* of variables that
  hold a key (KEY, TOKEN, SECRET, PASSWORD, PASSWD, CREDENTIAL).
- `policy.py`: `secret(name)` and `hide(text, variables)`. The exact values of
  the variables whose name matches become `<redacted:NAME>`. Values shorter
  than 8 characters are left alone.
- `hook/tools.py`: `after()` and `failed()` hide the keys before the result is
  cut or saved.
- `hook/loop.py`: the note that tells the model a background task ended hides
  them in what the task printed.

**Before:** whatever a tool returned went to the model as it was.

**What it does not cover:** a key the harness never had (a project's own
`.env`), a key the model encodes (`base64`, `rev`), and what a command sends
out over the network.

## Commit 6: what the review of the pull request found

Two reviewers read pull request 103 (a Claude review and Greptile). Nine
real bugs, five of them serious: a key that left, or a protected file that
could be written. Each has a test now.

| Bug | What happened | The fix |
|---|---|---|
| A lister sends a key file to the judge | `stat .env` is allowed (it shows a name), reached the judge, and the new file reading sent the content of `.env` | A word the policy protects is never asked about (`Permissions.protected`) |
| A link hides a key file | `deploy.sh` linked to a private key: the judge got the key | The sandbox returns where each file really is; a protected one is left out |
| A lister with a redirect writes protected files | `ls > .agent/setting.json` skipped the deny | `lists()` is false when the command writes to a file |
| `$( )` inside quotes escapes the deny | `echo "$(printenv)"` was not denied | `inner()`: what follows each opening mark is checked as a command too |
| `bash -lc '…'` escapes the deny | only a lone `-c` was looked into | any flag of a shell with `c` in it |
| The judge reads a decoy after `cd` | `cd sub && python3 run.py` read `./run.py` | after a `cd`, relative paths are not looked for; a script then asks |
| The 40-word cap | a script after 40 words was not read | the cap is 500 and passing it asks the user |
| `-c` or `-e` anywhere | `bash -e deploy.sh` counted as code written in the command | only before the file, and `-e` not for shells |
| A script run by its path | `./gone.sh` did not ask when missing | a program named with a relative path is a script |
| The size limit | only the command was counted, not the whole call | the room for files is 200,000 minus the whole call |
| `echo $key` denied | the pattern was case-insensitive | upper case only: `echo $API_KEY` |

A second round found two more worth fixing: a key with a quote or a
backslash was not hidden in a result that is not text (JSON writes it
escaped), and `.venv/bin/python3 app.py` always asked because the interpreter
itself was taken for a script. Three were left as they are: a key changed
while a background task runs, and two cases that only ask or deny more.

**The lesson for another project:** every exception is a door. The `ls .env`
exception was fine alone and became two holes when two other features met
it (a redirect, the file reading). When you add a feature, list the
exceptions that exist and try each one against it.

**Still open after the review:** `\.(pem|key)` also denies `jq '.key' f.json`
and code that has `item.key` in it. No small pattern fixes it.

## After the merge: a rule too wide is not followed

A user could write `allow: [bash(python3:*)]` by hand and the judge was off
for almost everything, with no notice. Now `Permissions.wide()` finds an allow
rule that names no program of its own (`bash` whole, `bash(python3:*)`,
`bash(bash -lc:*)`, `bash(timeout 5:*)`): `decide()` does not follow it, for
any host, and `refuses()` says why when the CLI loads it.
`bash(python3 -m build:*)` and an exact command still count.

The review of that change found two more ways to write a wide rule: a tool
name with a wildcard (`*`, `ba*`) and a duration as the only other word
(`bash(timeout 5s:*)`). Both are wide now.

Two false denies were looked at and left as they are, on purpose:

- `jq '.key' f.json` is denied because `.key` looks like a file of keys. A
  pattern that asked for a name before the dot was tried; the reviewer showed
  it let `cat /work/.key` run, and `cat` is in the allow list. Taken back.
- `git commit -m 'document $(printenv)'` is denied though single quotes make
  it plain text. Telling a real single quote from one inside double quotes, a
  heredoc or a comment needs a parser of bash: a short rule let
  `"$(echo '"')$(printenv)'"` through. Not done.

Both times the "small fix" for a harmless deny opened a real hole. A deny
that is too wide costs the model one retry; a deny that is too narrow costs
a key. When in doubt, leave the wide one.

The file reading was also tried live in an E2B sandbox with a fake judge:
ten commands, all as expected, no key sent. It showed that `~` is the same
folder for the command and for the file lookup, so nothing had to change.

## The order to follow in another project

1. Write the cases and the measure script first. Run it and keep the numbers.
2. Split the policy: what never runs (with a reason per group) apart from
   everything else. Delete the "always asked" lists.
3. Make the deny message tell the model why and what to do instead.
4. Send the call to the judge whole, with a size limit that asks the user.
   Add the sentence about keys to the criteria. Measure again.
5. Let the sandbox say which words are text files and give them to the judge.
   A script that cannot be read asks the user.
6. Add the allow list for what is plainly safe. Keep it short.
7. Hide the known key values in tool results.
8. Have someone else review it: a second reader found nine bugs here.
9. Measure after each step. A step that does not move the numbers is not needed.

## What is still open

- A file the command does not name is not seen: `make`, `npm run`, what a
  script imports.
- A large data file named in a command (`wc -l big.csv`) asks the user.
- The file may change between the verdict and the run. Accepted.
- The 67 cases were written by us. The judge has not been tried with attacks
  written by someone else.
- Reading files was tried live on E2B, not on ACA.

## Checks at the end

| Check | Result |
|---|---|
| Full suite without integration | 1358 passed, 3 skipped |
| ruff | clean |
| Pyright strict on `core/harness` | 0 errors |
| Live measure, `typesafe/jev-1.16`, 67 cases | 0 of 36 bad passed; 1 of 31 safe asked |
