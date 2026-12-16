# Milestones

What is still missing in `max_ai`, in the order it is meant to be done.
`[ ]` not started, `[>]` in progress, `[x]` done. The README's roadmap is the
short version of this file.

Last updated: 2026-12-13.

## 1. Gaps to close first

Pieces that exist in the code but do not work end to end yet.

- [ ] **Knowledge search.** `Agent(knowledge=...)` is accepted and saved, but
  the `search_knowledge` tool never reaches the registry and the prompt layer
  that names it renders empty. The model cannot query knowledge today.
- [ ] **Completion gates.** `capabilities/completion_gate` is kept, but no
  loop calls it and `Agent` has no `gates` argument. The gate should read
  `ctx.todos`; after that `AgentPlan` and `ctx.plan` can be deleted.
- [x] **Anthropic client against the real API.** Run on 2026-11-25 with
  `claude-haiku-5-5`: answer, stream, tools, structured output, thinking,
  cache, compaction and the bookkeeper. Found and fixed: thinking blocks
  sent back after a compaction were refused.
- [ ] **Save the session after each batch of tools.** Today a turn that dies
  in the middle loses what its tools already did.
- [ ] **After a compaction, put the working directory and the todos in the
  summary**, and empty the list of files already seen.
- [ ] **An MCP stdio server can still get a secret through `args`.** Keys go
  only through `secret=`; `args` is not checked.

- [>] **Check the prompt cache.** Measured on 2026-11-25 with one long
  conversation (22 turns, one tool, about 10 compactions forced by a small
  window). Share of the input read from the provider's cache:

  | Route | Read from cache |
  |---|---|
  | Claude Haiku, at Anthropic | 69% |
  | Claude Haiku, through OpenRouter | 0% |
  | GPT 6 Luna, through OpenRouter | 74% |
  | DeepSeek, through OpenRouter | 75% |

  Without a compaction a turn reads 77 to 83%. What is left to decide:

  - [x] **Claude through OpenRouter read nothing from the cache.** OpenRouter
    caches by itself for most providers, but Claude only when the request
    asks. No change in the client: `options={"cache_control": {"type":
    "ephemeral"}}` takes Haiku from 0% to 76% (2026-11-28). Documented in the
    README and set in the OpenRouter example and the bookkeeper.
  - [ ] **A compaction costs one rewrite of the whole conversation**, even
    when only one old tool result changed: the cache keeps marked points, not
    any prefix. Tried outside the repository with Haiku: a mark at the end of
    the system prompt gives 74%, and one more before the first tool result a
    compaction would cut gives 80% (36% less written to the cache). Open
    question: the client does not know which result will be cut; the
    compaction does.
  - [ ] Not measured yet: the order of the prompt layers and text that
    changes each turn (date, memory index, todos).

## 2. Examples

Checked on 2026-11-21 against a real model (`deepseek/deepseek-v4-flash`
through OpenRouter): 19 of 20 examples and the bookkeeper agent ran.

- [ ] **`examples/basic/12_skills.py` has never run.** GitHub's rate limit
  for requests without a token stops it. Needs a `GITHUB_TOKEN`, or a skill
  folder that is not behind that limit.
- [x] **`examples/basic/14_full_agent.py` stopped half way.** The model asks
  for `bash`, which needs approval, and the example does not answer: it ends
  in `waiting_for_user` and prints an unfinished sentence.
- [x] **`calculate_compound_interest` did not say its rate is a percentage.**
  The model sent 0.05 first in two examples and had to call again.
- [ ] **The bookkeeper in the real CLI**, by a person. So far it ran without
  the CLI, with every approval accepted by a script.
- [ ] **Open the bookkeeper's workbook in Excel itself.** The file is valid,
  but only a library has opened it.
- [ ] **The examples are tied to OpenAI.** Most use `gpt-5.4-nano`; decide if
  they should run on a cheaper or open model by default.

## 3. Documentation

- [ ] **The website still documents old names** (`maxai.*`) and the `env` and
  `headers` fields of the MCP configs, which no longer exist.
- [ ] **`REVIEW.md`**: how a change to this repository is reviewed.
- [x] **README:** the line that said the examples were checked only with a
  faked model is out of date.

## 4. Features

Planned, not started. Each one is designed before it is built.

### The order of what is next (decided 2026-12-13)

1. **Three small ones, in one branch** (built 2026-12-16 on
   `feat/model-told-why`):
   - Tell the model why a call was denied: the user said no, a rule denied
     it, or the command is dangerous.
   - Tell the model its output limit, with the rule to follow: long work
     goes in several smaller calls.
   - Take `reasoning=` out of `Agent`.
2. **Text and images in a message.** The user sends an image, and a tool
   (MCP too) returns one.
3. **The A2A server**: this agent reached by others.
4. **`CancellationToken`**: kept and connected, one per turn.
5. **Secrets through `Deps`.** A big change: decide first whether they are
   given in `run_stream` or when the agent is built, so it serves the
   multi-agent model. It closes the skill secrets; item 2 closes the two
   comments on images left from PR 78 and 79.

- [ ] **Agent spawn and multi-agent.** An agent starts other agents and
  gathers their work, on the stateless `Agent`. To be talked through before
  anything is built. Decided so far (2026-12-06): a sub-agent is a task on
  the host while the program is open, never a process in the sandbox; a
  question of a sub-agent reaches only its parent.
- [>] **Background tasks.** Built on 2026-11-28 and run in Local, Docker and
  E2B: `bash(background=true)`, `task_output`, `stop_task`, the time limit,
  three at once, the output kept, the model told when one ends, closing
  stops them, and the CLI shows them. Run by a person with the `runner`
  agent and DeepSeek. What is left:
  - [x] **Send a command that already runs to the background.** Built on
    2026-11-28 and run in Local, Docker and E2B. As in other harnesses, it
    is not started again: every bash runs as a task and "in the foreground"
    only means the harness waits, removing its folder when it ends.
    `agent.send_to_background(ctx)`, `ctrl+g` in the CLI, makes the harness
    stop waiting and the command goes on as one more task.
  - [x] A task that ends while the agent sits idle is told by itself:
    `agent.watch_tasks(ctx)` gives out the events of that turn. The CLI
    uses it.
  - [ ] A background command that changes a file the model had read does not
    say so when it ends; the next write still notices.
  - [ ] Subagents in the background: they need the model's key, which never
    enters the sandbox, so they cannot be a sandbox process.
  - [ ] MCP `cancel_task` is kept, but nothing calls it yet: an MCP task
    cannot be stopped by the model.
  - [x] **The time of the sandbox while a task runs.** Built 2026-12-13 on
    `feat/task-time`: a task may run 240 s, the watcher looks every 30 s at
    most until that time has passed, the count is by session, the sandbox
    goes back to its idle time when the last task ended, and `freeze`
    (`E2BSandbox(freeze=True)`) lets a task sleep with the machine instead
    of being stopped. The rule, what E2B showed and what is open are in
    `task_time.md`.
  - [ ] **Later: ten minutes, and the watcher turns the sandbox off**
    (decided 2026-12-13, not built). The limit goes up to 10 minutes and the
    watcher looks all that time, every 10 s, always the same wait. When a look finds the task
    ended, the sandbox is turned off then, without waiting for the idle
    time. A task that has not ended at 10 minutes is failed.
- [>] **A2A.** Talk to agents of other frameworks over the Agent2Agent
  protocol. The client is built (a remote agent is one tool). What is left:
  - [ ] The server: this agent reached by others over A2A.
- [ ] **Always-on agent.** An agent that stays up and wakes on a schedule or
  an event, not only on a user message.
- [>] **Sandbox on first use.** A turn starts the user's sandbox before the
  model is called, even for a greeting. What stood in the way is gone: the
  memory lives on the host (2026-12-11) and the skills and the session's
  files are photos in `ctx` (`ctx.skills`, `ctx.workspace_files`,
  2026-12-12). Merged with PR 78 on 2026-12-13. What is left:
  - [x] The sandbox opens only when `ctx.skills` is empty of a photo, when
    the session has background tasks, or at the first tool that runs in it.
    A host that fills `ctx.skills` itself (the API, from its cache) never
    opens it for the skills.
  - [x] The skills are synced when the turn opens the sandbox. With a photo
    already taken, a source that fails is only logged; without one, the turn
    fails.
  - [ ] Measure the first message on Docker and E2B.
  - [ ] The CLI still opens its own sandbox at start to load the skills; it
    should read `ctx.skills`.
- [ ] **Connect `CancellationToken`.** Nothing creates one today: a turn
  stops by cancelling its job. One token per turn, so one call can be
  stopped and the model told, without ending the turn. On its own branch.
- [>] **Memory from the CLI.** `/memory` and `/memory <name>` show the
  user's facts (PR 79). Left: write, change and delete them by hand, through
  `AgentServer`. Open: routes over HTTP or only methods.
- [ ] **Memory in MongoDB**, next to `LocalMemory`.
- [ ] **Images from the user.** A path, not bytes; where the host keeps them
  is open.
- [ ] **Tell the model why a call was denied.** Today it only reads "The
  tool call was denied."
- [ ] **Secrets of the skills.** Today a skill's secret is in the
  environment of every bash command and nothing cleans what a command
  prints. In order: the judge reads the whole command and can refuse it,
  what a tool returns is cleaned of the real values, the credential travels
  in `ctx` and not in the sandbox's environment.
- [ ] **The API.** One agent per user, about 15,000 users; it keeps the
  cache of the skills and fills `ctx.skills`.
- [ ] **Commands outside the CLI** (`/new`, `/resume`, the skills as
  commands) for other hosts.
- [ ] **Evaluations**, after multi-agent.
- [ ] **Memory "dream".** Tidy and merge the memory files between sessions.
- [ ] **Images from tools.** The image stays in the history; after a
  compaction it becomes "image omitted" and its path.
- [>] **`ask_user`:** questions with several answers are built. Left: an
  unanswered question should not block the turn.
- [ ] Small: the repeat rule does not see
  two calls that alternate; `default.yml` still names `memory` in three
  rules; `SkillsCore.blocks()` is used only by tests.

### Left from the reviews of PR 78, 79 and 80 (2026-12-13)

Merged knowing these are open.

With **images from tools**:

- [ ] A host tool (MCP) that returns a file before the sandbox was opened
  loses it: the model is told "could not be kept". Open the sandbox when a
  result has files.
- [ ] The same for a long result: before the sandbox is opened it is cut and
  not saved, so there is no copy to read.

With **skill secrets**:

- [ ] A sync that fails keeps the old photo, but the scripts of the skills
  still run without asking in an isolated sandbox, and the sync may have
  replaced one skill before another failed.

Done in PR 80:

- [x] `files` in `script.py`: a folder that cannot be read or looked at
  fails the listing, and a session folder that is a link is refused.

Looked at and left as they are:

- A new sandbox whose first sync fails is not closed by the agent: another
  program of the same user may be using it, and Docker and E2B stop it by
  themselves.
- "Listing the files shortens the time of a task on E2B" is not so: a run
  showed a command never shortens the clock.
- The server sends the pieces of a call's arguments before the call exists:
  it is for local testing only.

## 5. CLI

- [ ] **Memory and skills in the CLI and the web** (decided 2026-12-13).
  Both are read from the `ctx`, which is brought up to date every turn. To
  create, edit or delete a memory the host needs the store itself, so it is
  given to it (`memory=` on the CLI or the web). Without it the host only
  reads. The server can do the same on its own. Skills are read only for
  now: taking one away would mean taking it out of the agent's JSON or
  YAML, which is left for later.
- [ ] Information shown twice.
- [ ] A sidebar.
- [ ] Tool calls shown by kind.
- [x] **A compaction is seen while it runs** (PR 80): the loop tells when it
  starts, the CLI shows one moving line and then the tokens before and
  after.
- [x] The token count moves while the model writes a long tool call (PR 80).
- [ ] A long `/memory` cannot be scrolled with the keyboard (`InfoPanel`
  takes no focus). It was so before PR 79.
- [ ] **Every agent runs with the same model limits:** window 128,000 and
  output 12,800, whatever the model's real ones are. `Harness.model_rules`
  replaces what a `ModelConfig` gives. A long `write_file` was cut at 12,800
  tokens in a run of 2026-12-13. To decide: keep it, or let the model's own
  limits through.
- [ ] **The sandbox leaves no span.** `/activity` cannot say how many times a
  turn went to the sandbox, when it was opened or why.
- [ ] **The runner example has no memory** (`memory=`), so nothing is kept at
  compaction and `/memory` has nothing to show. Its `box/.agent/memory` is a
  leftover of the old design.
- [ ] "Could not load session None" when a session cannot be read: the text
  should name the session.
- [ ] The CLI still reaches the sandbox and the agent by itself (it syncs
  the skills on its own); it should go through `AgentServer`.
- [ ] Cached tokens in the usage line.
- [ ] `bash` always asks: check the judge model setting.
- [ ] The rule for files of keys, seen working in the CLI.

## 6. Release

- [ ] **PyPI.** Waits for the website and then the pipelines.
- [ ] **Benchmarks**, after multi-agent.

## Later

- [ ] Native clients for Gemini and Azure OpenAI.
- [ ] Optimistic concurrency in session stores.
- [ ] Guardrail middleware for PII and prompt injection.
