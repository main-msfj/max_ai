# Pending

What is still missing in `max_ai`. Only what is left: what is done is in
`CHANGELOG.md`. `[ ]` not started, `[>]` in progress. Each feature is talked
through before it is built. Check the code before trusting a line here.

Last updated: 2026-12-18.

## 1. Next

- [>] **Knowledge base.** Built: `CoreKnowledge`, `LocalKnowledge` (SQLite)
  and the `search_knowledge` tool. Left:
  - [ ] A store for production, with a search of its own (`_find`):
    `LocalKnowledge` reads every row at each search. The MongoDB one was
    taken out with the old design; it comes back on the new parent.
  - [ ] `min_score` 0.35 was measured with the local model on 40 texts;
    another model (OpenAI) has another scale, not measured.
  - [ ] A long text is not split: past `max_tokens` the model sees only its
    start. Split texts into blocks at `add`, or let the model read the rest.
  - [ ] A rare code the embedding model does not understand is no longer
    saved by its word alone. Not seen in the measure; watch for it.
- [ ] **Memory in Azure Blob Storage**, next to `LocalMemory`. A store writes
  only `_get`, `_put`, `_remove` and `_list`; one fact, one blob, in the
  user's folder.
- [ ] **Sandbox in Azure Container Apps (ACA)**, next to Docker and E2B.
  Measure before building on a guess: on E2B a command never shortens the
  machine's clock, only `keep` does, and a pause keeps files and processes.
- [ ] **Agent spawn and multi-agent.** An agent starts other agents and
  gathers their work, on the stateless `Agent`. Decided (2026-12-06): a
  sub-agent is a task on the host while the program is open, never a process
  in the sandbox (the model's key never enters it); its question reaches only
  its parent. Design notes: `report/05` and `report/06`.

## 2. Gaps

Pieces that exist in the code but do not work end to end.

- [ ] **Completion gates.** `capabilities/completion_gate` is kept, but no
  loop calls it and `Agent` has no `gates` argument. The gate should read
  `ctx.todos`; after that `AgentPlan` and `ctx.plan` can be deleted.
- [ ] **An MCP stdio server can still get a secret through `args`.** Keys go
  only through `secret=MCPSecret(...)`; `args` is not checked.
- [ ] **With `LocalSandbox` the model's commands run on the host**, so one
  could write the user's permissions YAML (`~/.max_ai/permissions/`) and give
  itself `always-approve`. Keep the file out of its reach, or always ask for
  a call that names it.
- [>] **Secrets of the skills.** The value is still in the environment of
  every bash command and nothing cleans what a command prints. In order: the
  judge reads the whole command, can refuse it and the model is told why;
  then what a tool returns is cleaned of the real values
  (`<redacted:NAME>`); last, the key travels outside the sandbox's
  environment.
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
- [ ] **Always-on agent.** It stays up and wakes on a schedule or an event.
  Design notes: `report/04`.
- [ ] **Memory in MongoDB**, next to `LocalMemory` (one document per fact).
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
- [ ] **Show what could not be connected.** The agent gives a
  `ConnectionErrorEvent`; the CLI does not draw it.
- [ ] **The web UI** (`feat/webui`, not committed) still uses the old
  `Secret(...)`.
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
- [ ] The bookkeeper in the real CLI, by a person, and its workbook opened in
  Excel itself.
- [ ] The runner example has no `memory=`; its `box/.agent/memory` is a
  leftover of the old design.
- [ ] The examples are tied to OpenAI (`gpt-5.4-nano`): decide the default.
- [ ] The website still documents old names (`maxai.*`).
- [ ] `REVIEW.md`: how a change to this repository is reviewed.
- [ ] The automatic review has not been seen with Fable, and its long call is
  not streamed: it may be cut now and then.

## 6. Release

- [ ] **PyPI.** Waits for the website and then the pipelines.

## Later

- [ ] Native clients for Gemini and Azure OpenAI.
- [ ] Optimistic concurrency in session stores.
- [ ] Guardrail middleware for PII and prompt injection.

## Decided: not to do

- The conversation is saved once, when the turn ends. A program that dies in
  the middle loses that turn.
- No freezing on Docker (`docker pause`, `docker checkpoint`).
- Images between agents (A2A): text and data only.
- A new sandbox whose first sync fails is not closed by the agent: another
  program of the same user may be using it.
- A chat turn does not renew the sandbox's time.

## Edge cases

Not planned work: one becomes work only when it is seen happening.

- **`keep` on E2B after the machine was deleted elsewhere** (measured
  2026-12-13): connecting creates a new, empty machine and the agent goes on
  working on it. If seen: make `keep` fail when the machine is not the one
  the agent opened, and drop it from `_boxes`.
