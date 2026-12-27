# Pending

What is still missing in `max_ai`. Only what is left: what is done is in
`CHANGELOG.md`. `[ ]` not started, `[>]` in progress. Each feature is talked
through before it is built. Check the code before trusting a line here.

Last updated: 2026-12-26.

## 1. Next

The order, decided 2026-12-26: (1) slow MCP calls go on in the background,
(2) subagents too, (3) the user corrects a subagent while it works, (4) the
API. The scheduled tasks come later.

Talked through on 2026-12-26, nothing built. One piece for (1) and (2), work
that lives on the host after its call:

- The call waits for the first of: its end, the user, or a time. Then the model
  reads "still working, do not repeat it" as the call's result, and the turn
  goes on. What it answers comes later as a new `[harness]` message.
- Its key is `(user_id, session_id, tool_call_id)`, never the `run_id`: the
  answer may come in a later turn. It keeps the key, not the `ctx`.
- The live wait is in memory, behind a small interface. With the API another
  version saves the result in the database and tells the other processes. It
  tells when it ends; nobody asks every few seconds.
- If the process dies the work is lost, and the model is told.
- A long result is cut as in any other call.
- Proposed: an MCP call goes by itself after 60 seconds; when the user writes,
  both go; Esc stops the main agent only, the rest from `/tasks`; 3 subagents
  at once for each user, the ones in the background included.

Confirmed 2026-12-27: what is proposed above, and also:

- 5 MCP calls in the background for each user; the sixth is waited for as today.
  A fourth subagent does not start: the model is told to wait for one to end.
- What a conversation waits for is saved with it, once, at the end of the turn.
- A limit for the whole process, and a line to wait in: with the API, measured first.

Built 2026-12-27: the MCP calls (`HostTasks`, `HARNESS_BACKGROUND_SECONDS`,
`HARNESS_BACKGROUND_CALLS`, a `background` span in the traces). Next, each in its
own PR: the subagents, then writing to one that works. Known: a middleware's
`tool` sees that the call still works, not its late answer; one that cleans
results does not clean it.

Still being discussed (2026-12-26), nothing decided:

- Idea for the API: a table of subtasks (user, session, call, type, state,
  result, last sign of life). The process that started one waits for it and
  writes its result; the API looks at the table every few seconds, with one
  query for all the users, and tells the agent. No sign of life for 2 minutes:
  lost. It may take the place of telling the other processes.
- Temporal (open source, MIT) was looked at: it saves every step, and the loop
  saves once, at the end of the turn. It would break that design, so not now.

- [>] **Agent spawn and multi-agent.** Done (2026-12-20, branch
  `feat/spawn-agent`): `spawn_agent`, a subagent with an empty conversation
  on the host, inside the parent's tool call; depth 1, the parent's tools and
  permissions, no `ask_user`, its own time, several at once, one stopped
  alone, and its block in the CLI. Left: talking to a subagent again (the
  parent sends it a new message or a correction, while it works or after it
  answered, and it goes on with what it already knows: today its conversation
  is thrown away when it ends); and the web. Run
  live on 2026-12-20 (E2B, a cheap model): three at once, one stopped alone,
  a denial in mode `ask` and a real timeout all worked; what they found is
  in Gaps. A declared, separate
  agent is A2A only (2026-12-18). Old design notes: `report/05`, `report/06`.
- [>] **Permissions: the policy denies, the judge reads the whole code.**
  Done: the policy as groups of
  `deny` with their reason, nothing "always asked", a company's file only
  adds; the judge reads the call whole (over 200 KB the user is asked, and a
  bash command is denied) and
  the text files a command names, which the sandbox finds; an `allow` list in
  the policy runs without the judge (`ls`, `pytest`, `git commit`…). Left:
  - [ ] Denied though harmless: `.key` in `jq '.key' f.json` or `item.key`
    in inline code looks like a file of keys. Asking for a name before the
    dot was tried and taken back: `cat /work/.key` then ran.
  - [ ] The deny reads what is written, so a command put together while it runs
    is not seen: `a=su; ${a}do x`, `base64 -d x | bash`, a script. In `ask` they are
    asked; in `always-approve` only the sandbox stops them.
  - [ ] Known, not fixed: a text file named like an interpreter and run after
    a `cd` (`cd tools && ./python3 -c '…'`) is not read for the judge.
  - [ ] A file piped to a shell after a `cd` (`cd tools && cat x.sh | bash`) is
    not read either: the judge sees only the command.
  - [ ] A file the command does not name is not seen: `make`, `npm run`,
    what a script imports. A large data file named in a command asks the user.
  - [ ] The values of the keys are hidden in what tools return and in what a
    background task printed, but not a key the harness never had.
  - [ ] Measure again with more and harder cases
    (`scripts/measure_judge.py`).
- [>] **Sandbox in Azure Container Apps (ACA)**: `AcaSandbox` is built and
  seen live (2026-12-18). Left:
  - [ ] Its SDK is a beta, pinned at `azure-containerapps-sandbox` 0.1.0b4.
    1.0.0b3 came out on 2026-12-18 (Python 3.13 or later only) and was never
    tried: read its changes and run the live tests before moving to it.
  - [ ] With `freeze=True`, a task that wakes after more than `delete_seconds`
    was never seen live; such a sandbox is not deleted by Azure.
  - [ ] Azure's own delete time is not exact: 120 s asked gave ~300 s.
  - [ ] Two programs that create a user's sandbox at once keep one and delete
    the other; in the instant between, a command may run in the one deleted.
  - [ ] Its live tests need the Azure variables and `TEST_USER_ID`, whose
    container must exist: they do not run in CI.

- [ ] **Talking to a subagent that works.** The user tells the main agent
  "tell the docs one I want markdown" and it passes it on; one that already
  ended is for later. Talked through on 2026-12-22, nothing built. Today the
  main agent waits for its subagents, so it reads the user only when they end.
  - Idea: when the user writes, the waiting `spawn_agent` calls go on in the
    background by themselves, on the host (as `send_to_background` does for
    bash), and the main agent reads the message. No `background` parameter for
    the model. To decide: this, or in the background from the start.
  - There already: the subagent's inbox, read before each model call;
    `background` and `tell_background`, for bash, MCP and A2A.
  - Missing: a subagent that lives on the host after its call, its type in
    `BackgroundType`, and a tool `message_subagent(id, message)`.
  - Proposed, not decided: Esc stops the main agent only; they die with the
    program; what they spend goes to the turn that tells their end; the
    sandbox is not closed as idle while one uses it.

## 2. Gaps

Pieces that exist in the code but do not work end to end.

- [ ] **Completion gates.** `capabilities/completion_gate` is kept, but no
  loop calls it and `Agent` has no `gates` argument. The gate should read
  `ctx.todos`; after that `AgentPlan` and `ctx.plan` can be deleted.
- [ ] **The tool call a stopped subagent was in gets no closing event.** A
  host closes it when the `spawn_agent` result arrives (the CLI does).
- [ ] **What a middleware keeps in `state(ctx)` is not shared with a spawned
  agent.** Each one runs with its own `RunContext`. The budget counts it: its
  totals are per user, in the store. To do together with moving
  `middleware_state` out of `RunContext`.
- [ ] **The cost in the traces charges cached tokens as any input.** It
  reads the prices of the `ModelConfig`; the budget has its own (`Price`).
- [ ] **An MCP stdio server can still get a secret through `args`.** Keys go
  only through `secret=MCPSecret(...)`; `args` is not checked.
- [ ] **With `LocalSandbox` the model's commands run on the host.** A call
  that names the user's permissions YAML (`~/.max_ai/permissions/`) is denied
  by the policy; a script that writes it without naming it is not. Keep the
  file out of the model's reach.
- [>] **Secrets of the skills.** The value is still in the environment of
  every bash command. Done: what a tool returns is cleaned of the real values
  (`<redacted:NAME>`). Left: the key travels outside the sandbox's environment.
- [ ] **A host tool (MCP) that returns a file or a long result before the
  sandbox was opened loses it**: "could not be kept", or cut with no copy to
  read. Open the sandbox when a result needs it.
- [ ] **A skills sync that fails keeps the old photo**, but the sync may have
  replaced one skill before another failed, and their scripts still run
  without asking in an isolated sandbox.
- [ ] The image of an MCP task that ends in the background is not shown, only
  its text.
- [ ] A2A was not tried against an agent of another framework. Its tasks live
  in memory: after a restart a cancelled question is not known as such. Keep
  them in the database, with the API.
- [ ] **A tool that returns a text gets it JSON-encoded in its message**
  (`ToolDispatcher.tool_message`): the model reads it inside quotes, with
  its line breaks escaped. Decide: text as it is, JSON only for the rest.
- [ ] Small: the repeat rule does not see two calls that alternate;
  `default.yml` still names `memory` in three rules; `SkillsCore.blocks()` is
  used only by tests.

## 3. Features

- [ ] **Any slow call to the background.** Today only a bash command can be
  let go while the turn waits for it; an MCP call or any slow tool should be
  too.
- [>] **Background tasks.** Left:
  - [ ] Ten minutes, and the watcher turns the sandbox off (decided
    2026-12-13): the limit goes from 240 s to 10 minutes, the watcher looks
    every 10 s, and when a look finds the task ended the sandbox is turned
    off then. A task not ended at 10 minutes is failed. Open: a look in the
    last 90 s raises the machine's time again; and pausing at once when no
    task is left (measure first how long E2B takes to pause and to wake).
  - [ ] A background command that changes a file the model had read does not
    say so when it ends; the next write still notices.
  - [ ] The user can stop an MCP task (`agent.stop_background`, `/tasks`);
    the model cannot: its `stop_task` is only for the sandbox.
  - [ ] Two programs of the same user (two CLI windows) do not see each
    other's tasks: each agent keeps its own count.
- [ ] **A tool to schedule tasks**, later: the user asks for something at an
  hour, or every so often, and the agent does it then. It needs a host that
  stays up, so after the API. A part of the always-on agent below.
- [ ] **Always-on agent.** It stays up and wakes on a schedule or an event.
  Design notes: `report/04`.
- [ ] **Memory in MongoDB**, next to `LocalMemory` and `AzureBlobMemory` (one
  document per fact).
- [ ] **A knowledge store for many texts.** `LocalKnowledge` reads every row
  of its source at each search; a store with a search of its own writes
  `_find`. Not MongoDB (decided 2026-12-18).
- [ ] **Memory "dream".** Tidy and merge the facts between sessions. Design
  notes: `report/08` (written when the memory lived in the sandbox).
- [ ] **The API.** One agent per user, about 15,000 users. It keeps the cache
  of the skills and fills `ctx.skills`: a child of `SkillsCore` that answers
  `keys()` and `pack(name)` from its cache, so the source gets one request
  per skill every few minutes whatever the number of users.
- [ ] **Commands outside the CLI** (`/new`, `/resume`, the skills as
  commands) for other hosts.
- [ ] **Evaluations** and **benchmarks**, after multi-agent.
- [ ] **Prompt cache.** A compaction costs one rewrite of the whole
  conversation. Tried outside the repository with Haiku: a cache mark before
  the first tool result a compaction would cut gives 80% read from cache
  instead of 74%. Open: the client does not know which result will be cut;
  the compaction does. Not measured: the order of the prompt layers and the
  text that changes each turn (date, memory index, todos).
- [ ] Measure the first message on Docker and E2B, now that the sandbox opens
  on first use.

## 4. CLI and web

Done last.

- [>] **Memory by hand.** `/memory` shows the facts. Left: create, edit and
  delete, through `AgentServer` (create and edit are the same call:
  `update`). Open: HTTP routes or only methods; does a delete ask "are you
  sure?"; should an open conversation see the edit at once
  (`ctx.memory_index` is a photo); fields on screen or `$EDITOR`.
- [ ] **The skills come from `ctx.skills`.** The CLI still opens its own
  sandbox at start to load them (`_load_skills`): a second copy for the same
  user, and the lazy sandbox saves nothing. Delete it and read the photo
  after each turn. Lost: a brand new conversation shows no `/skill` commands
  until its first turn ends (or copy the photo of the user's last session).
- [ ] **The web UI** is merged (PR 99). Left: `web.py` accepts an `Origin`
  equal to its own host, which the testing server refuses: review it.
- [ ] Deleting a fact with its approval, seen in the CLI on
  `AzureBlobMemory`.
- [ ] **The sandbox leaves no span**: `/activity` cannot say how many times a
  turn went to the sandbox, when it was opened or why.
- [ ] A long `/memory` cannot be scrolled with the keyboard (`InfoPanel`
  takes no focus).
- [ ] "Could not load session None" should name the session.
- [ ] `bash` always asks: check the judge model setting. The rule for files
  of keys, seen working in the CLI.
- [ ] Information shown twice; a sidebar; tool calls shown by kind.

## 5. Examples and documentation

- [ ] `examples/basic/12_skills.py` has never run: GitHub's rate limit stops
  it without a `GITHUB_TOKEN`.
- [ ] The examples are tied to OpenAI (`gpt-5.4-nano`): decide the default.
- [ ] The website still documents old names (`maxai.*`).
- [ ] `REVIEW.md`: how a change to this repository is reviewed.
- [ ] The automatic review was seen with Fable once (PR 100): it was not
  cut, and one of its three findings was half right. Its long call is not
  streamed: it may be cut now and then.

## 6. Release

- [ ] **PyPI.** Waits for the website and then the pipelines.

## Later

- [ ] Subagents, only if a real case asks for it: a start from the parent's
  conversation (`fork`), and a question from the subagent to its parent. Today
  it gets the whole task and says in its answer what it could not do.
- [ ] Native clients for Gemini and Azure OpenAI.
- [ ] Optimistic concurrency in session stores.
- [ ] Guardrail middleware for PII and prompt injection.

## Decided: not to do

- In mode `ask`, `write_file` and `edit_file` run without asking, for the agent
  and its subagents (2026-12-22). A subagent has nobody to ask: it could only read.
- The conversation is saved once, when the turn ends. A program that dies in
  the middle loses that turn.
- No freezing on Docker (`docker pause`, `docker checkpoint`).
- Images between agents (A2A): text and data only.
- No MongoDB store for knowledge.
- The knowledge does not split a document into chunks: the application adds
  one rule or one section per `add`.
- A new sandbox whose first sync fails is not closed by the agent: another
  program of the same user may be using it.
- A chat turn does not renew the sandbox's time.

## Edge cases

Not planned work: one becomes work only when it is seen happening.

- **Knowledge: a rare code the embedding model does not understand** is not
  saved by its word alone, since only the meaning decides what is given. Not
  seen in the measure of 2026-12-18.
- **`keep` on E2B after the machine was deleted elsewhere** (measured
  2026-12-13): connecting creates a new, empty machine and the agent goes on
  working on it. If seen: make `keep` fail when the machine is not the one
  the agent opened, and drop it from `_boxes`.
