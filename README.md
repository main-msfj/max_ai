# Max AI

Max AI is a Python framework (3.11+) for building tool-using LLM agents. One
`Agent` instance serves one user, in as many conversations as they open: each
conversation lives in a `RunContext` that your application keeps and saves, not
in the agent. A built-in *harness* checks the agent when it is built, adds the
tools it needs, decides which tool calls may run, and compacts the conversation
when the context window fills.

Status: alpha (0.1.0, unreleased). The core was rewritten in November 2026 and
the API may still change. See [Status and known gaps](#status-and-known-gaps).

## Installation

```bash
pip install maxai                       # the package is "maxai", the import is "max_ai"
pip install "maxai[cli,embeddings,tracing,mongodb,e2b,azure]"
```

| Extra | Adds | For |
|---|---|---|
| `cli` | textual | the terminal UI (`max_ai.interface.cli.run_cli`) |
| `embeddings` | fastembed | local embeddings (`FastEmbedEmbedding`) |
| `tracing` | OpenTelemetry SDK + OTLP exporter | sending traces to Langfuse or any OTLP backend |
| `mongodb` | pymongo | `MongoDBSessionStore` and the MongoDB quota store |
| `e2b` | e2b | `E2BSandbox` |
| `azure` | azure-storage-blob, azure-identity, azure-containerapps-sandbox (beta) | `AzureBlobMemory` and `AcaSandbox` |
| `a2a` | a2a-sdk | calling other agents (`A2AAgentConfig`) and being called (`A2AServer`) |

For development: `uv sync --group dev`.

## Quick start

```python
import asyncio

from max_ai import Agent, OpenAIChatCompletionClient, tool
from max_ai.types.run_context import RunContext


@tool(read_only=True)
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


async def main() -> None:
    agent = Agent(
        name="helper",
        description="A small assistant that can add numbers.",
        instructions="Answer briefly.",
        client=OpenAIChatCompletionClient(model="gpt-4o-mini"),  # reads OPENAI_API_KEY
        toolset=[add],
    )
    ctx = RunContext(user_id="ana", session_id="first")
    state = await agent.run("What is 21 + 21?", ctx)
    print(state.finish_reason, state.text)
    await agent.close()


asyncio.run(main())
```

`run()` returns a `LoopState`: the answer as text (`state.text`) and as a message (`state.message`),
why the turn ended (`state.finish_reason`), the token `usage` and the number of
model calls (`iteration`). The conversation stays in `ctx`; pass the same `ctx`
to continue it.

### With a sandbox, skills and memory

```python
from max_ai import Agent, OpenRouterChatCompletionClient
from max_ai.capabilities.memory import LocalMemory
from max_ai.capabilities.sandbox.docker import DockerSandbox
from max_ai.capabilities.skills import GitHubSkills
from max_ai.capabilities.tools import BashTool

agent = Agent(
    name="analyst",
    description="Builds reports from the user's files.",
    instructions="Work in the session folder. Say what you changed.",
    client=OpenRouterChatCompletionClient(model="openai/gpt-4o-mini"),  # OPENROUTER_API_KEY
    toolset=[BashTool()],                       # skills need bash
    sandbox=DockerSandbox(networks=["pypi.org", "files.pythonhosted.org"]),
    skills=GitHubSkills("org/agent-skills", ["create-report"]),  # GITHUB_TOKEN for private repos
    memory=LocalMemory("./memory"),             # one .md per fact, on the host
)
```

## Architecture

One `Agent` instance serves one user: it holds their permissions and their
keys. For many users, build one instance for each from the same YAML. It keeps
no conversation: each turn receives a `RunContext`, works on it and gives it back changed. The
application decides where that context is stored.

```text
┌─────────────────────────────── Your application ───────────────────────────────┐
│  RunContext, one per (user_id, session_id)     Stores: local, SQLite, MongoDB  │
│  messages · tool_state · todos · summary · inbox load(ctx) / save(ctx)         │
└─────────────────────────┬──────────────────────────────────────▲───────────────┘
                          │ agent.run(task, ctx)                 │ LoopState
                          ▼                                      │
┌──────────────────────────────────── Agent ─────────────────────┴───────────────┐
│                                                                                │
│  ┌───────────── Harness ─────────────┐   ┌────────── MiddlewareChain ────────┐ │
│  │ checks the agent when it is built │   │ Tracing first, then yours         │ │
│  │ adds its own tools                │   │ (Logging, Budget, ...)            │ │
│  │ permissions · judge · retries     │   │ wraps turn · model · stream · tool│ │
│  └───────────────────────────────────┘   └───────────────────────────────────┘ │
│                                                                                │
│  ┌────────── NativePrompt ───────────┐   ┌──────────── ReactLoop ────────────┐ │
│  │ the system prompt, from layers    │──▶│ model ⇄ tools until it answers    │ │
│  │ stable first, for the cache       │   │ Compaction: Summary or Sliding    │ │
│  └───────────────────────────────────┘   └───────┬─────────────────┬─────────┘ │
│                                                  │                 │           │
│                                  ┌───────────────▼──────┐  ┌───────▼─────────┐ │
│                                  │ CoreLLMClient        │  │ ToolDispatcher  │ │
│                                  │ Chat Completions     │  │ ToolRegistry    │ │
│                                  │ Responses · Messages │  │ HarnessToolHook │ │
│                                  └──────────────────────┘  └───────┬─────────┘ │
└────────────────────────────────────────────────────────────────────┼───────────┘
                                                                     │
                     ┌───────────────────────────┬───────────────────┤
                     ▼                           ▼                   ▼
          ┌─────────────────────┐   ┌─────────────────────┐  ┌───────────────────┐
          │ Your tools          │   │ Harness tools       │  │ MCP tools         │
          │ @tool, CoreTool,    │   │ ask_user, todos,    │  │ stdio or HTTP     │
          │ BashTool()          │   │ files, read_skill   │  │ run on the host   │
          └──────────┬──────────┘   └──────────┬──────────┘  └───────────────────┘
                     │ bash, files             │
                     ▼                         ▼
          ┌────────────────────────────────────────────────┐
          │ Sandbox, one per user: Local · Docker · E2B    │
          │ .agent/  setting.json · skills/ · tasks/       │
          │          workspace/<session>/ · tmp/<session>/ │
          └────────────────────────────────────────────────┘
```

| Box | Where | What it does |
|---|---|---|
| `Agent` | `agents/agent.py` | holds the pieces, locks each session, binds the user's sandbox, builds the registry and the prompt, starts the loop |
| Harness | `core/harness/` | the fixed rules: sizes, the tools it adds, who may run what, the judge, memory at compaction |
| `MiddlewareChain` | `core/middleware/` | your code around the whole turn, each model call, each stream and each tool call |
| `NativePrompt` | `capabilities/stacks/` | puts the prompt layers in order: policy, yours, tools, skills, workspace, memory, session |
| `ReactLoop` | `capabilities/loop/react/` | moves the turn; a `LoopHook` decides at each step (stop, note, refuse) |
| `CoreLLMClient` | `capabilities/clients/` | one family per API format; every one gives back the same `LLMResponse` |
| `ToolDispatcher` | `core/tool/` | checks, asks permission, runs and closes each tool call |
| Sandbox | `capabilities/sandbox/` | where commands, files and skills live, apart for each user |

### One turn

```text
 agent.run("task", ctx)
        │
        ▼
 ┌──────────────────────────────────────────────┐
 │ 1. lock (user_id, session_id)                │  other sessions run in parallel
 │    task → ctx.inbox                          │
 └──────────────────────┬───────────────────────┘
                        ▼
 ┌──────────────────────────────────────────────┐
 │ 2. get ready                                 │
 │    look at the skills and background tasks   │  the sandbox opens when needed
 │    registry = yours + harness + MCP          │  first name wins
 │    permissions from the agent's policy       │
 │    system prompt from the layers             │
 │    harness checks prompt and tool sizes      │
 └──────────────────────┬───────────────────────┘
                        ▼
 ┌──────────────────────────────────────────────┐
 │ 3. ReactLoop                                 │
 │                                              │
 │    ┌─▶ hook.before_model  (stop? note?)      │
 │    │   compact if the window is filling      │
 │    │   call the model (retries, middleware)  │
 │    │   hook.after_model   (stop? refuse?)    │
 │    │          │                              │
 │    │     tool calls? ── no ──▶ end           │
 │    │          │ yes                          │
 │    │   run them: read-only in parallel (8)   │
 │    │          │                              │
 │    │   one waits for the user? ─ yes ─▶ end  │  waiting_for_user
 │    │          │ no                           │
 │    └──────────┘                              │
 └──────────────────────┬───────────────────────┘
                        ▼
 LoopState: message · finish_reason · usage · iteration
 the conversation stays in ctx: save it, pass it again
```

The turn ends when the model answers without tools (`stop`, `length`), a
call waits for the user (`waiting_for_user`), the limit is reached
(`max_iterations`, 50), a rule stops it (repeated calls, empty answers), a
middleware stops it, or it fails (`error`, `cancelled`).

### One tool call

```text
 the model asks for a tool
        │
        ▼
 ┌─────────────────────── middleware.tool ────────────────────────┐
 │                                                                │
 │  call_tool(name, args)? it becomes the call to the real tool   │
 │  unknown tool, bad arguments, no sandbox   ──▶ error result    │
 │                                                                │
 │  permission                                                    │
 │    the policy's deny ▶ your deny ▶ your ask ▶ your allow       │
 │    no rule: the tool's approval_mode                           │
 │    a call would ask: the judge may let it run (optional)       │
 │       │                  │                     │               │
 │     allow               ask                  deny ──▶ result   │
 │       │                  └──▶ waits for agent.approve(ctx, id) │
 │       ▼                       then agent.run(None, ctx)        │
 │  execute, with a timeout (TOOL_TIMEOUT_SECONDS)                │
 │  hook.after / hook.failed                                      │
 └────────────────────────────────┬───────────────────────────────┘
                                  ▼
                 ToolMessage back into ctx.messages
```

An error or a denial is not raised: it goes back to the model as the tool's
result, and the turn goes on.

## The Agent

```python
Agent(
    name, description, instructions, client,
    *, toolset=None, mcp=None, a2a=None, memory=None, knowledge=None, skills=None,
    middlewares=None, output_format=None, prompt_layers=None,
    sandbox=None, policy=None,
)
```

| Argument | Type | Notes |
|---|---|---|
| `client` | `CoreLLMClient` | `OpenAIChatCompletionClient`, `OpenAIResponsesClient`, `OpenRouterChatCompletionClient` or `AnthropicClient` |
| `toolset` | list of `CoreTool` | your tools, `FunctionAsTool` / `@tool`, `BashTool()` |
| `mcp` | `StdioMCPServerConfig` / `HTTPServerConfig` | tools from MCP servers |
| `a2a` | list of `A2AAgentConfig` | remote agents, one tool each |
| `sandbox` | `SandboxCore` | `LocalSandbox`, `DockerSandbox`, `E2BSandbox`, `AcaSandbox` |
| `skills` | `SkillsCore` | `LocalSkills`, `GitHubSkills`; needs a sandbox and `BashTool()` |
| `memory` | `CoreMemory` | `LocalMemory(path)`: Markdown files on the host; `AzureBlobMemory(account, container)`: blobs in Azure. Neither needs a sandbox |
| `middlewares` | list of `CoreMiddleware` | `LoggingMiddleware`, `BudgetMiddleware`, `TracingMiddleware` |
| `output_format` | pydantic `BaseModel` class | structured final answer in `state.message.structured_output` |
| `prompt_layers` | list of `CoreLayer` | your own prompt text, e.g. `CustomLayer("...")` |
| `knowledge` | list of `CoreKnowledge` | texts the model searches with `search_knowledge` |
| `policy` | `AgentPolicy` | what never runs, the user's own rules and the mode |

Methods:

- `await agent.run(task, ctx)` runs one turn and returns a `LoopState`.
- `agent.run_stream(task, ctx)` yields only the text of the answer as it is written.
- `agent.run_stream_events(task, ctx, stream=False)` yields every `CoreEvent`
  (model calls, chunks, tool calls and results, compaction, errors), for UIs and debugging.
- `await agent.approve(ctx, call_id, always=False)` approves a call that waits
  for the user; then call `agent.run(None, ctx)` to continue. With `always=True`
  the rule is kept in `agent.policy.permission` for the host to save (never for
  code the model writes: `python3 x.py`, `bash -c …`).
- `await agent.close()` refuses new runs, waits for running ones, then closes MCP
  connections, the users' sandboxes and the client. `Agent` has no `async with`.

What the user says may be text, an image, or a list of them in the order the
model reads them. An image is its bytes: downloading one from a link is the
host's work.

```python
from pathlib import Path

from max_ai.core.inputs.image import ImagePart

photo = ImagePart(data=Path("receipt.jpg").read_bytes())
await agent.run(["How much did I pay?", photo], ctx)
await agent.say(ctx, photo)   # while a turn runs: read before its next model call
```

JPEG, PNG, WebP and GIF (its first picture). Each image is turned upright and
made smaller, to 1,200 pixels on its longest side, and counts 1,500 tokens. It
stays in the conversation until a compaction takes its message out. The images
a tool or an MCP server returns go the same way, next to its text: at most
five of one result, the rest only saved in the sandbox. A damaged image, or any
image when the model has `ModelConfig(supports_vision=False)`, is a
`ValueError` before anything is kept; from a tool it stays as text.

Pausing for the user:

```python
state = await agent.run("Clean the build folder", ctx)
if state.finish_reason == "waiting_for_user":
    for record in ctx.tool_state.records.values():
        if record.is_pending_approval:
            await agent.approve(ctx, record.id)   # or record.reject()
    state = await agent.run(None, ctx)
```

Questions from `ask_user` are in `ctx.tool_state.pending_user_input`; answer
with `record.store_result(AskUserTool.answer(record, answers))` and run with
`None`. If the user sends a new message instead, the waiting calls are closed
without running.

The constructor checks every piece and raises a clear error: wrong types,
skills without a sandbox, skills without `BashTool()`, bash without a
sandbox, and the harness token limits below.

## The harness

`max_ai/core/harness/` holds the rules applied to every agent.

**Rules when the agent is built** (`rules.py`): description and instructions
at most about 100 tokens each, each tool description at most 100, your prompt
layers at most 1,500 together; at run time all loaded tools at most 20,000 and
the system prompt at most 10% of the window (a prompt under 2,000 tokens only
logs a warning). The harness also limits the model: a `max_context_window` over
128,000 or a `max_output_tokens` over 12,800 is lowered to that, with a warning.
A smaller one stays: set it for a model with a small window.

**Tools it adds** (`Harness.tool_combination`):

| Tool | When |
|---|---|
| `ask_user`, `write_todos` | always |
| `read_file`, `write_file`, `edit_file` | with a sandbox |
| `read_skill` | with skills |
| `enter_worktree`, `exit_worktree` | when `bash` is in the toolset |
| `task_output`, `stop_task` | when `bash` is in the toolset: they look at its [background tasks](#background-tasks) and stop one |
| `search_tools`, `call_tool` | when deferred tools (`deferred=True`) take 5,000 tokens or more; below that they are loaded directly |

A plan the agent writes with `write_todos` waits for the user: it becomes the
list only when accepted, and a rejection goes back to the model with what the
user said. Marking a step as started or done never asks.
`HARNESS_PLAN_APPROVAL=false` turns it off.

`bash` itself is never added: pass `BashTool()` in `toolset`. A tool of yours
with the same name wins. `TracingMiddleware` is always added first.

**Permissions** (`core/harness/permission/`): `default.yml` holds the policy
of the harness, `PermissionPolicy` reads and checks it, and
`Permissions.decide()` answers with a `Verdict`: the action (`allow`, `deny`,
`ask` or `none`), the reason in words for the user, and whose rule it was.
Every tool call goes through it, whatever the tool. An agent is given both
parts as `Agent(policy=AgentPolicy(policy=..., permission=...))`, each an object
or its YAML text: `policy` is what a company adds to the harness's own (`None`:
nothing), `permission` is what one user chose, their `mode` and their `allow`,
`ask` and `deny` lists (`None`: a user who chose nothing). The agent reads no
store and starts no sandbox for them: the host loads each YAML and, after a
change, saves `agent.policy.permission.to_yaml()`. A policy may also name
`denied_tools`, tools that never run. A rule is `tool` or `tool(pattern)`: a path pattern for file
tools; for bash the exact command, `bash(pytest -q)`, or a word prefix,
`bash(git status:*)`. A rule without a pattern may name several tools:
`exa__*` is a whole MCP server. Deny wins, then ask, then allow; a compound
command needs every part allowed, and a prefix rule speaks for one command
only: `git status:*` does not allow `git status && npm publish`. A script of
a skill this agent was given runs without asking in every mode (the `trusted` list:
`python3 <skills folder>/…/script.py`), unless your `deny` or `ask` names it,
and only in a sandbox that isolates (Docker, E2B): there the model cannot write
that folder. In `LocalSandbox` it follows the mode and the rules, like any
command, and so does the script of a skill left in the folder from before, or
one with a wrapper before it, `..` or a quote in the path, output sent to a
file, or a part built while it runs (`$(…)`).

**The policy** (`default.yml`) comes before any rule, and no rule, no mode and
no approval lifts it. A call it denies never runs, and the model is told why
and to do the task another way or tell the user. Its `deny` is made of groups,
each with its `why`:

| Group | What never runs |
|---|---|
| `machine` | becoming root (`sudo`, `su`, `doas`), disks and power (`mkfs`, `wipefs`, `dd of=/dev/…`, `shutdown`, `reboot`), `mount`, users (`passwd`, `useradd`), the firewall, `kill -9 -1`, a fork bomb |
| `everything` | `rm`, `shred`, `find -delete`, `chmod -R` or `chown -R` on `/`, the home, `.`, `..` or one of the agent's folders whole |
| `harness` | anything that names `setting.json` or the user's permissions (`~/.max_ai/permissions`), and any write into the skills folder |
| `key_files` | anything that names a file of keys: `.env` (not `.env.example`), `*.pem`, `*.key`, `id_rsa`, `credentials`, `.netrc`, `.npmrc`, `.pypirc`, `.git-credentials`, `.ssh/`, `.aws/`, `.kube/config` |
| `variables` | printing the environment: `env`, `printenv`, `export -p`, `set`, `/proc/…/environ`, `echo $…KEY`, `$…TOKEN`, `$…SECRET`, `$…PASSWORD` |
| `staying` | editing the `crontab`, `authorized_keys` |

A command is read as bash reads it (quotes, comments, heredocs; `permission/shell.py`),
part by part, behind what hides it (`timeout`, `env X=1`,
`sh -c '…'`, `$(…)`). The groups that go by a name (`harness`, `key_files`) are
for every tool, `read_file(".env")` too; one command alone that only shows names
(`ls .env`, `stat`, `test -f`) may still name them. A name is only what is
written in the call: `grep -r KEY .` reads `.env` without naming it, and so does
a script that opens it, so the real protection is a sandbox where that file does
not exist. Deleting a file or a folder of the work (`rm -rf build`), `git push
--force` and the like are not in the policy: the mode decides.

A company's own file only adds to it: `AgentPolicy(policy="deny:\n  publishing:
\n    why: it publishes\n    commands: ['^npm\\s+publish']")`, or
`PermissionPolicy.load(path)`. It may bring groups of its own (not one of the
names above), `denied_tools`, `mode`, and more entries for the lists a bash
command is read with (`allow`, `readers`, `wrappers`, `never_kept`,
`trusted`); it takes nothing away. `harmless` and `listers` take no
more, it is an error: with `cat` in them, `cat .env` would run. Your own `deny` adds to it too.

The policy also has a short `allow` list: the first words of bash commands that
run in every mode with no question and no judge. Ours has what only reads
(`ls`, `cat`, `grep`, `git status`, `git diff`…), tests and checks (`pytest`,
`python3 -m pytest`, `ruff`, `pyright`, `mypy`), `git add`, `git commit`,
`mkdir` and `touch`. It counts only for a command as written: one that writes
to a file (`>`), has a part built while it runs (`$(…)`), brackets, or a hidden
name with a wildcard (`cat .e*` may be `.env`) is not in it, and
joined commands (`|`, `&&`) need every one of them there. Nobody looks at what
is in this list: `pytest` runs the tests the model wrote, and adding an
interpreter (`python3`) would turn the judge off for almost everything. Deny
comes first, and your own `ask` too.
One kind of `allow` rule of your own is not followed, and the CLI says why
when you write it: `bash` whole, or a prefix that names no program, only an
interpreter or a command that runs another (`bash(python3:*)`,
`bash(bash -lc:*)`, `bash(timeout 5:*)`). It would let any code run without
the judge. `bash(python3 -m build:*)` and an exact command are fine; to let
everything run there is the mode `always-approve`.
Without a matching rule, the tool's own `approval_mode` decides (`BashTool`
asks, the file tools run).

**Modes** (`hook/tools.py`): the rules say what a call is; the mode says what
happens with it. A user who chose nothing starts in `ask`; a host changes it
with `agent.policy.permission.mode = mode` and saves the user's YAML. A policy
that sets `mode` gives it to every user, whatever they chose: an agent with no
person behind it can be set to `always-approve` this way. The model has no way
to change it, as long as the host keeps those files where the model's commands
cannot write. A change
counts from the next tool call, also in a turn that is running; a background
task already started goes on.

| Mode | Denied (the policy, your `deny`) | Your `ask` | Your `allow` | No rule, the tool would ask |
|---|---|---|---|---|
| `ask` | never runs | asked | runs | asked |
| `auto` | never runs | asked | runs | the judge; asked when it is not sure |
| `always-approve` | never runs | runs | runs | runs |

`always-approve` is the same in every sandbox: with `LocalSandbox` the commands
run on your own machine, and only what is denied is stopped. An MCP
tool runs on its server, not in the sandbox, and the harness cannot know what it
does inside: in `always-approve` it runs without asking. Use `deny` for the ones
you never want.

**Judge (the mode `auto`)** (`permission/judge.py`): set
`HARNESS_JUDGE_MODEL` (and `OPENROUTER_API_KEY`) and, in the mode `auto`, a call
that would otherwise ask, of any tool, is sent to that model on OpenRouter's
decisions endpoint. Without a model, `auto` asks as `ask` does. If
it is at least `HARNESS_JUDGE_MIN_SAFE` (0.9) sure the call is safe, it runs
without asking. An auto-approved tool never reaches it: there is no question to
take away.
It only removes questions; it never overrides the policy, your deny or your ask, and
any failure falls back to asking. It reads the call whole: code written in the
command (`python3 -c`, a heredoc, `bash -c`, a loop, `$(…)`) is judged like any
other. A call of more than 200,000 characters is not sent: the user is asked. A bash
command that long is denied, and the model is told to write it to a file.
It also reads the files a bash command names: the sandbox says which words of
the command are text files, seen from the folder bash is in and read as the
model's own user, and their content goes with the call (`python3 app.py`,
`./deploy.sh`, `bash build.sh`). When a script given to an interpreter is not
found, or the call and its files are more than 200,000 characters together,
the user is asked; a program run by its path (`./deploy.sh`) counts as a
script. After a `cd`, a relative path is not looked for: it would be read from
the wrong folder. A file the policy protects is never read for the judge, nor
one that is a link to it. What it does not see: a file the command does not name
(`make`, `npm run build`, what a script imports), and a file changed between
the verdict and the run. **Data flow:** each judged call sends the tool's name
and description, its parameters whole, the text files a bash command names and
the user's last message to OpenRouter (the description and the message cut at
4,000 characters). A file of keys never goes: the policy denies a call that
names one before the judge is asked.

**Keys hidden in results** (`permission/policy.py`, `hide`): a key can come back in what a
tool returns without the call naming it (`grep -r KEY .`, a script that prints
`os.environ`). Before the model gets a result or an error, the exact values of
the variables the sandbox gives its commands (`extra_env` and the user's own)
whose name looks like a key (`secret_names` in the policy: KEY, TOKEN, SECRET,
PASSWORD…) become `<redacted:NAME>`; the copy saved of a long result and
what a background task printed too. It knows only those values: a key of a
file the harness never had, one the model encodes (`base64`) and what a
command sends out over the network are not covered. The log a task leaves in
the sandbox keeps what the task printed.

**Memory at compaction** (`hook/loop.py`): when messages leave the window, a model
extracts up to 5 facts the user stated about themselves or their work and saves
them to the memory (`HARNESS_MEMORY_AT_COMPACTION=false` turns it off).

## Capabilities

### Clients

`OpenAIChatCompletionClient(model, api_key=None, base_url=None, ...)` and
`OpenRouterChatCompletionClient(model, ..., fallback_models=None, provider=None)`,
both on the Chat Completions API. Without `api_key` they read `OPENAI_API_KEY`
/ `OPENROUTER_API_KEY`; the serialized config stores only the variable name.
`options={...}` is sent as is (temperature, top_p...). There is no Ollama
client; an OpenAI-compatible server can be used through `base_url`.

Through OpenRouter most models use the provider's cache by themselves; Claude
does only when asked. Without this option a Claude model reads nothing from
the cache; with it, about three quarters of a conversation's input:

```python
OpenRouterChatCompletionClient(
    model="anthropic/claude-haiku-5.5",
    options={"cache_control": {"type": "ephemeral"}},
)
```

Other models ignore the option, so it is safe beside `fallback_models`.

`OpenAIResponsesClient(model, ...)`, from `max_ai.capabilities.clients.openai`,
calls OpenAI's Responses API: its newer models reason and call tools in the
same turn there, which Chat Completions refuses. Thinking is
`ModelConfig(thinking={"reasoning": {"effort": "low", "summary": "auto"}})`.
Nothing is stored on OpenAI's side; the model's reasoning comes back encrypted,
is kept with the message and is sent again in the next call.

`AnthropicClient(model, ...)`, from `max_ai.capabilities.clients.anthropic`,
calls Claude through Anthropic's Messages API and reads `ANTHROPIC_API_KEY`.
Every call is streamed, the request is cached by the provider, and a model
with `ModelConfig(supports_thinking=True)` thinks by itself and shows a
summary; how deep is `thinking={..., "output_config": {"effort": "high"}}`.
The blocks of an answer with thinking are kept with the message and sent back
as they came.

Every client gives back the same `LLMResponse`, whatever format its provider
speaks. There is one family per format: Chat Completions, Responses and
Messages.

### Tools

```python
from max_ai import FunctionAsTool, ToolApprovalMode, tool

@tool(approval_mode=ToolApprovalMode.ASK_APPROVED)
def send_invoice(customer_id: str) -> str:
    """Send the open invoice to a customer."""
    ...

def get_weather(city: str) -> dict:
    """Return the current weather for a city."""
    ...

weather = FunctionAsTool(get_weather, read_only=True, deferred=True)
```

Name, description and JSON schema come from the signature and docstring.
`@tool` defaults to `AUTO_APPROVED`; `FunctionAsTool` and `CoreTool` default
to `ASK_APPROVED`. `read_only=True` lets calls run in parallel; `deferred=True`
keeps the tool out of the prompt until found with `search_tools`.

### MCP

```python
from max_ai.base import MCPSecret
from max_ai.capabilities.mcp import HTTPServerConfig, StdioMCPServerConfig

mcp = [
    # A server reached by URL: the key goes in a header of every request.
    HTTPServerConfig(
        server_id="docs", url="https://example.com/mcp",
        secret=MCPSecret(type="bearer", keys=["DOCS_TOKEN"]),
    ),
    # A server started as a process: it gets the keys as environment variables.
    StdioMCPServerConfig(
        server_id="crm", command="uvx", args=["crm-mcp"],
        secret=MCPSecret(type="env", keys=["CRM_KEY"]),
    ),
    StdioMCPServerConfig(server_id="fetch", command="uvx", args=["mcp-server-fetch"]),
]
```

`MCPSecret(type="api_key", header="x-api-key", keys=[...])` sends the key in
another header.

Servers connect on the first run and are shared until `agent.close()`. Each has
`connect_timeout_seconds` (30) and `retry_after_seconds` (60). One that fails
never stops the turn: a `ConnectionErrorEvent` says which and why. MCP tools default to
`ASK_APPROVED` (`approval_mode`, `tool_approval_modes`) and run in the host
process, not in the sandbox.

### Secrets and deps

The config of an agent holds only the names of its keys: `MCPSecret`,
`A2ASecret` and `SkillSecret`. The values come with the run, and are never
looked for in the environment nor stored:

```python
await agent.run(
    "How much did we sell?", ctx,
    secrets={"DOCS_TOKEN": token, "CRM_KEY": key},
    deps={"db": connection},
)
```

`secrets` are all the keys the agent works with from then on; a run without
them keeps the last ones. When a key changes, its MCP server is connected
again with the new one. A key that is missing turns off only what needs it.
`deps` are your own objects, for the function tools of that turn:
`tool_ctx.deps["db"]`. `cli`, `serve`, `AgentServer` and `A2AServer` take both.

### Stopping a turn

Give the turn a `CancellationToken` and call `cancel()` from anywhere, also
from another thread:

```python
from max_ai.core.cancellation import CancellationToken

token = CancellationToken()
job = asyncio.create_task(agent.run("Send the report", ctx, cancellation=token))
token.cancel()
state = await job          # state.finish_reason == "cancelled"
```

It stops whatever the turn is doing: the model, a compaction or every tool at
once. It is not an error: each open call gets its answer, the model is told it
was interrupted, and the next message goes on with the same `ctx`. Each turn
takes a new token. With streaming, the text the model had already shown stays in
the conversation, so "go on" works. What a tool already did is not undone, and:

| Tool | What it hears |
|---|---|
| `bash`, an `async` function | it is stopped |
| MCP | the server is told; whether it stops is up to the server |
| a function without `async` | it goes on in its thread: it should look at `tool_ctx.cancelled` and return |
| background tasks, and work another agent (A2A) already took | they go on; `agent.stop_background` stops them |

`esc` in the CLI and `AgentServer.stop` use this same token.

### Sandbox

Commands, file tools and skills live in the user's sandbox, in an
`.agent/` folder with `setting.json`, `skills/`, `workspace/<session>/`,
`tmp/<session>/` and `tasks/<session>/`.

```python
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.sandbox.docker import DockerSandbox
from max_ai.capabilities.sandbox.e2b import E2BSandbox

LocalSandbox(root="./box")                                  # this machine, not isolated
DockerSandbox()                                             # built from our Dockerfile
DockerSandbox(dockerfile="./coding.Dockerfile", networks=["pypi.org"])
E2BSandbox(networks=["pypi.org"])                           # E2B_API_KEY, maxai[e2b]
```

Security:

- **`LocalSandbox` is not isolation.** Commands run as you, on your machine.
  The environment is filtered (API keys in your process are not passed), but a
  command can still read any file you can, including `.env` and `~/.ssh`. All
  users of one `LocalSandbox` share the same `root/.agent`. Use it for local
  development only. Use `DockerSandbox` or `E2BSandbox` for untrusted users or
  content (web pages, uploaded files, third-party skills).
- **`DockerSandbox`** runs one container per user (`docker-sandbox-<user_id>`)
  with a volume of the same name. The model's commands run as uid 1000 with
  `--cap-drop ALL`, `no-new-privileges` and a read-only root filesystem; they can
  write only the workspace, tmp and tasks, not `setting.json` or the skills,
  and cannot read `setting.json`: only the harness reads it.
  With no `networks` there is no network; `networks=[...]` is an allowlist of
  domains reached through a proxy (HTTP(S) clients that honour `HTTPS_PROXY`).
  An open domain such as github.com is also a way to send files out. Limits:
  `memory="2g"`, `cpus=2`, `processes=512`. The host needs the `docker` CLI.
- **`E2BSandbox`** runs a cloud machine per user; commands run as a user
  without sudo, with the same network allowlist model. The machine pauses when
  nobody uses it and the next command wakes it, with its files and with what
  was running. A background task is stopped at `HARNESS_TASK_SECONDS` as in
  any sandbox; with `E2BSandbox(freeze=True)` it has no limit of its own: it
  sleeps with the machine and goes on when the user comes back.
- **`AcaSandbox`** runs a sandbox of an Azure Container Apps sandbox group per
  user (`pip install 'maxai[azure]'`; its SDK is a beta):

  ```python
  from max_ai.capabilities.sandbox.aca import AcaSandbox

  AcaSandbox(subscription_id, resource_group, sandbox_group, region,
             storage_account, networks=["pypi.org"], delete_seconds=300)
  ```

  - It enters with the Azure identity (`DefaultAzureCredential`), which needs
    the role "Container Apps SandboxGroup Data Owner" on the group. No key.
  - The sandbox is thrown away: it sleeps after `HARNESS_SANDBOX_IDLE_SECONDS`
    (keeping its files and what was running), Azure deletes it about
    `delete_seconds` later, and the next command creates another in ~2 s.
  - What outlives it is `.agent/workspace`: the user's own Blob container,
    named as the user id, in `storage_account`. The container must exist and
    the group's managed identity must be able to write it; in the storage
    nothing is created. In the group, a volume is registered that names it.
  - A mounted Blob keeps no owners or permissions and is slow with many small
    files (200 files: 30 s). So `setting.json`, the skills, tmp and the tasks
    stay on the sandbox's own disk: skills are installed again in a new
    sandbox, and what `pip` installed is gone with the old one.
  - Commands of the model run as user 1000 with no capability (Azure's own
    `exec` is root). `networks` are the hosts it may reach, subdomains
    included; empty means none. `disk`, `cpu` and `memory` choose the machine.
- Only variables named in `extra_env` (and the keys of the skills' `SkillSecret`) reach the
  commands.

### Background tasks

A command that takes long does not have to hold the turn. The model calls
`bash(command, background=true)`: the command starts inside the sandbox and
the call returns at once with a task id, so the agent goes on with the
conversation.

| Tool | What it does | Asks the user |
|---|---|---|
| `bash(command, background=true)` | starts the command and returns its task id | as any bash command |
| `task_output(task_id)` | how a task is and its last lines; without an id, the list | no |
| `stop_task(task_id)` | stops a task and everything it started | no |

A small process stays beside each task inside the sandbox: it applies the time
limit, keeps what the task prints and writes how it ended, so none of it
depends on the agent's process staying alive. Its record is the folder
`.agent/tasks/<session>/<id>/`.

- **How it ends:** `done` (by itself, with its exit code), `cap` (stopped at
  `HARNESS_TASK_SECONDS`), `stopped` (by `stop_task` or by closing the agent)
  or `lost` (it is not running and never said how it ended).
- **How long the sandbox stays on:** a turn that leaves a task running tells
  the sandbox to stay on for `HARNESS_TASK_SECONDS` and one more look of the
  watcher; the turn that finds its tasks ended puts it back to
  `HARNESS_SANDBOX_IDLE_SECONDS`, unless another conversation of the user
  still has one. A conversation that never had a task tells it nothing
  (`sandbox.keep(seconds)`; today `E2BSandbox` and `AcaSandbox` follow it).
- **A task past its time:** it is stopped (`cap`) and its report stays. A
  sandbox with `freeze = True` (`E2BSandbox(freeze=True)`) gives it no limit:
  when the time passes the machine sleeps, the task with it, and it goes on
  when the user comes back.
- **The model is told:** before each model call the harness checks the tasks
  the conversation still expects and adds one `[harness]` message for each
  that ended, with how it ended and its last lines. On the first model call
  of a turn it also says which ones are still running.
- **While nobody writes:** a host (a CLI, a web page, an API) watches with
  `BackgroundWatcher`. It looks at bash's tasks and the MCP servers' after
  5 s, 10 s, 20 s, then every 30 s (`HARNESS_TASK_WATCH_SECONDS`, doubling up
  to `HARNESS_TASK_WATCH_MAX_SECONDS`, until `HARNESS_TASK_SECONDS` has
  passed, so the last look sees how a task at its limit ended) and gives
  out a `BackgroundTask` (`type`, `id`, `state`, `name`) for each one that
  ended, once. After the last look it gives out the ones still running and
  stops until the next turn. `agent.tell_background(ctx)` runs the turn that
  tells the model. The CLI does this.

  ```python
  from max_ai.background import BackgroundWatcher
  from max_ai.base.sandbox import TaskStatus

  async for task in BackgroundWatcher(agent).watch(ctx):
      if task.state is not TaskStatus.RUNNING:
          async for event in agent.tell_background(ctx):
              ...
  ```
- **Limits:** `HARNESS_TASK_MAX` tasks at once per session; the output keeps
  its beginning and its end up to `HARNESS_TASK_OUTPUT_CHARS`; the last ten
  tasks that ended are kept, older ones are removed when a new one starts.
- **Closing:** `agent.close()`, which the CLI calls when it
  ends, stops the tasks still running. A process killed outright cannot do
  that: its tasks end by themselves or at the time limit.

**A slow MCP call goes on by itself.** The turn waits for it up to
`HARNESS_BACKGROUND_SECONDS`, or until the user writes or presses `ctrl+g`. Then
the model reads that it still works, the turn goes on, and its answer arrives
later as a `[harness]` message, cut and cleaned as any result. `esc` leaves it
going; `agent.stop_background` stops it. One user has at most
`HARNESS_BACKGROUND_CALLS`; the next call is waited for. These calls live in the
program: when it closes they are cut, and the conversation is told they were
lost. A script that only calls `agent.run` needs `BackgroundWatcher` to get a
late answer, or `HARNESS_BACKGROUND_CALLS=0` to always wait.

**Every command runs the same way.** A command that waits (no `background`) is
started exactly as a background one; the only difference is that the harness
waits for it. When it ends its result is returned and nothing of it is left.
The same text reaches the model as always: exit code, output, notes.

So a command that already runs can be sent to the background, without
starting it again:

| How it stops being waited for | What happens to the command |
|---|---|
| it ends, or its `timeout` passes | its result is returned (after a timeout: stopped, exit code 124) |
| the turn is cancelled (`esc` in the CLI) | it is stopped |
| `agent.send_to_background(ctx)` (`ctrl+g` in the CLI) | it goes on as one more task of the session; the call answers with its task id and the turn continues |

A command sent this way is a task like any other: the model is told when it
ends and `task_output` / `stop_task` work on it. It may be a fourth one
running, since a person asked for it; the model still cannot start more than
`HARNESS_TASK_MAX`. What it changes is not checked when it ends: the folder
it ended in is not kept, and a file the model had read is noticed at the
next write.

In the CLI a background command has its own tag, the line at the bottom counts
the tasks that run, and `/tasks` lists the ones still running, bash's and
the MCP servers', to stop one from there (`agent.stop_background(ctx, task)`):
no turn starts, and the model reads it with the next message. While a command is waited for,
its card and the status line name the key that sends it to the background.

### Subagents

The agent can give one task to a subagent and wait for its answer:

```python
from max_ai.capabilities.tools.bash import BashTool
from max_ai.capabilities.tools.spawn_agent import SpawnAgentTool

agent = Agent(..., toolset=[BashTool(), SpawnAgentTool()])
```

The model gets `spawn_agent(description, task)`: `description` is 3 to 5
words shown to the user, `task` is all the subagent knows. A subagent is this
same agent with a new, empty conversation. It runs on the host, inside the
parent's tool call, in the same session and sandbox. Only its last message
comes back, as the tool's result.

- **Its tools:** the parent's, but not `spawn_agent` (one level only) nor
  `ask_user`.
- **Permissions:** the parent's policy, mode and judge, never more. A call
  that would ask a person is denied, and the subagent's turn goes on. The
  judge reads what the user asked, not the task the model wrote.
- **Time and count:** one works at most `HARNESS_SUBAGENT_SECONDS`; a user
  has at most `HARNESS_PARALLEL_SUBAGENTS` at work, those in the background too
  (see [Configuration](#configuration)). One more does not start, and the model
  is told.
- **Events:** what it does comes out of `run_stream_events` wrapped in a
  `SubagentEvent`: `tool_call_id` is the parent's `spawn_agent` call, `event`
  is the subagent's own. Its tokens are added to the turn's `usage`.
- **Stopping:** `agent.stop_subagent(ctx, call_id)` stops one; the turn goes
  on and the model is told. Cancelling the turn stops the ones it waits for.
- **In the background:** the turn waits for its subagents until the user
  writes or presses `ctrl+g`. Then they go on by themselves, as a slow MCP call
  does (see [Background tasks](#background-tasks)), and each one's answer
  arrives as a `[harness]` message. Their events are not given out any more.
  Their tokens are added to the turn that tells their end; a budget is charged
  at once.

Limits, for now:

- Two subagents must not change the same file through bash. The file tools
  refuse a write to a file that changed since it was read; bash does not.
- A subagent's conversation is thrown away when it ends.

`example-deploy/coffee-agent/` is an agent to see it working.

### Skills

A skill is a folder with a `SKILL.md` (frontmatter `name`, `description`) and
optional scripts. `LocalSkills(path, skills=[...])` reads `<path>/<name>/`;
`GitHubSkills(url, skills=[...])` downloads each folder through the GitHub API
(`url` may be `org/repo` or `https://github.com/org/repo/tree/<branch>/<folder>`;
token from `token=` or `GITHUB_TOKEN`, never serialized). Skills are
installed into the sandbox and updated when their hash or git id changes; the
prompt lists their descriptions and the model reads one with `read_skill`.
`secret=SkillSecret(keys=["PDF_KEY"])` names the keys their commands see as
environment variables. Check each skill's license.

### Memory

The memory lives on the host, not in the sandbox. `LocalMemory(path)` keeps one
Markdown file per fact in `<path>/<user_id>/<name>.md`, which the user can read
and edit by hand. An index of the facts (one line each, up to 200) is shown in
the system prompt: it is read when a session opens and again after a compaction.

`AzureBlobMemory(account, container)` keeps the same text in Azure Blob
Storage, one blob per fact in `<container>/<user_id>/<name>.md`
(`pip install 'maxai[azure]'`):

```python
from max_ai.capabilities.memory import AzureBlobMemory

AzureBlobMemory("myaccount", "memories", account_key_env="AZURE_STORAGE_KEY")  # by the account key
AzureBlobMemory("myaccount", "memories")                                       # by the Azure identity
```

- `account_key_env` is the name of the variable that holds the key; the key
  itself is never stored. Without it, it enters with `DefaultAzureCredential`
  (`AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_CLIENT_SECRET`, a managed
  identity or `az login`).
- It creates nothing: the account and the container must exist.
- The index comes from one listing: type and description are also kept as the
  blob's metadata. A blob edited by hand keeps its old line in the index.
- The agent does not close it: `await memory.close()` when your program ends.

The model has three tools: `read_memory(name)`, `update_memory(name, type,
description, content)`, which always takes the whole fact and replaces the one
with that name, and `delete_memory(name)`, which asks the user first. A fact
has a name of letters, digits and hyphens, a `type` the model chooses, a
`description` of one line (150 characters) and its `content` (4,000 characters:
a fact is small, so `read_memory` always shows it whole).

For another storage, inherit from `CoreMemory` and write `_list`, `_get`,
`_put` and `_remove`.

### Knowledge

Texts the agent can search, shared by all its users. They live on the host.
The agent only searches; the application adds the texts.

```python
from max_ai.capabilities.knowledge import LocalKnowledge

kb = LocalKnowledge(
    "hr_policies",                            # the model picks a source by its name
    "Vacation, expenses and office rules.",   # it reads this to know when to search
    "kb.sqlite3",
)
await kb.add("Vacation is asked for in the HR portal.", {"file": "vacation.md"})

agent = Agent(..., knowledge=[kb, other])
```

The model gets one tool for all the sources, `search_knowledge(knowledge,
query)`. A result gives where a text comes from (its metadata) and then the
text.

| Parameter | Default | What it does |
|---|---|---|
| `search_type` | `"hybrid"` | `"hybrid"`: words and meaning together. `"bm25"`: words only, with no embedding; it finds little in Chinese and never across languages |
| `top_k` | 5 | blocks one search gives |
| `max_tokens` | 2000 | the most one block gives; a longer one is cut and says so, and stays whole in the store |
| `min_score` | 0.35 | for `"hybrid"`: a block is given only when its meaning is this close to the question; a shared word alone is not enough. 0.35 was measured to fit the local model and OpenAI's `text-embedding-3-small` and `-large`; measure it for another model |
| `embedding` | the local model | needs `pip install 'maxai[embeddings]'`, or pass `OpenAIEmbedding(...)` |

- `await kb.add(text, metadata=None, id=None)` saves the text as one block.
  Without `id` the same text added twice stays one block.
- **Splitting is yours.** The harness does not cut a document into chunks:
  add one rule or one section per `add`, each shorter than `max_tokens`, with
  the metadata that says where it comes from. Of a longer block the model
  sees only the start, and it cannot read the rest.
- `await kb.delete(id)` takes one block out.
- Each vector is stored with the model that made it. A search with another
  model fails and names both; `await kb.reembed()` embeds them again, on
  purpose.
- The agent does not close a knowledge source: several agents may share one.
  Close it with `await kb.disconnect()`, or use `async with kb:`.

`LocalKnowledge` reads every row of its source at each search and ranks them
in memory: for development, not for tens of thousands of blocks. For another
storage, inherit from `CoreKnowledge` and write `_stored`, `_put` and
`_remove`; a backend with a search of its own also writes `_find`.

### Compaction

The loop is the harness's: at most `HARNESS_MAX_ITERATIONS` model calls a
turn, and the `COMPACTION_*` settings. It uses `SummaryCompaction`: when the messages fill `threshold` (0.8) of the room, long
old tool results are cut, then old messages are replaced by a summary. The
summary model is `SUMMARY_MODEL` on OpenRouter if that variable and
`OPENROUTER_API_KEY` are set, otherwise the agent's own model.
`SlidingWindowCompaction` drops old messages without a summary. Both are in
`max_ai.capabilities.compaction`.

### Prompt layers

The system prompt is built by `NativePrompt` from layers in a fixed order (stable
parts first, for provider caching): task analysis, rendering, agent policy,
your layers, tools, skills, knowledge, workspace, memory, session. Add your
own text with `prompt_layers=[CustomLayer("Our refund policy: ...")]`
(`from max_ai.capabilities.stacks import CustomLayer`).

### Middleware

Subclass `CoreMiddleware` and override any of `turn`, `model`, `stream` and
`tool`; each receives `call_next`. Keep per-turn data in `self.state(ctx)`,
never on `self`, and raise `self.stop(...)` to end the turn. Built-ins in
`max_ai.capabilities.middleware`: `LoggingMiddleware`, `BudgetMiddleware` and
`TracingMiddleware` with `configure_langfuse()`.

`BudgetMiddleware` limits what each user spends, in dollars per week:

```python
from max_ai.capabilities.middleware import BudgetMiddleware, Price
from max_ai.capabilities.quota_store import LocalQuotaStore

budget = BudgetMiddleware(
    usd_per_week=7,
    prices={"model-name": Price(input=1.0, output=4.0, cached=0.1)},  # USD per million tokens (example)
    store=LocalQuotaStore("data/quota"),
)
agent = Agent(..., middlewares=[budget])

await budget.used("ana")  # how full each limit is, in percent, and when it starts again
```

- A user has two limits, filled by the same spending: the week, and a seventh
  of it in each 5 hours (1 dollar here). Each period starts with the first
  thing the user spends in it.
- Everything counts, in all the user's conversations: the agent, its subagents,
  the summaries, the memory and the judge. An agent called over A2A does not.
- With a limit used up, the next model call does not happen. The turn ends with
  `finish_reason="budget_exceeded"` and tells the user when to go on. At 80 %
  a `QuotaWarningEvent` warns them, once per period.
- Every model needs its price, also those of `SUMMARY_MODEL` and
  `HARNESS_JUDGE_MODEL`: without it the agent is not built. When the provider
  says what a call cost (OpenRouter does), that is what counts; with your own
  provider key there, only its fee.
- What a call cost is known when it ends, so the last one may go a little over.
  One that is cut halfway costs an estimate: what went in, all at the price of
  new input, and what it had written. One that fails costs nothing.
- `LocalQuotaStore` is for one process; for several, use `MongoDBQuotaStore`.

### Sessions

The host loads and saves conversations; the agent never touches the store.

```python
from max_ai.capabilities.session_store import LocalSessionStore

store = LocalSessionStore("./sessions")             # one JSON file per session
# or SQLiteSessionStore("./sessions.db"): every session in one database file
# or MongoDBSessionStore (maxai[mongodb])
ctx = await store.load("ana", "first") or RunContext(user_id="ana", session_id="first")
await agent.run("Continue.", ctx)
await store.save(ctx)
```

### Serialization

Every component is plain data with no secrets: `agent.serialize()`,
`Agent.deserialize(data)`, `agent.to_yaml()` / `Agent.from_yaml(path_or_text)`,
`to_json()` / `from_json()`. Python-function tools cannot be stored; expose
them through MCP. Classes outside `max_ai` load only after
`allow_providers("my_pkg.")` or `MAXAI_ALLOWED_PROVIDERS`.

### CLI

```python
from max_ai.interface.cli import run_cli      # maxai[cli]

await run_cli(agent, store=LocalSessionStore("./sessions"), user_id="ana")
```

It closes the agent when it ends. See [max_ai/interface/cli/README.md](max_ai/interface/cli/README.md).

### Server (to try an agent)

```python
from max_ai.interface.server import serve

serve(agent)      # http://127.0.0.1:8000, this machine only
```

A small HTTP server to try an agent, not an API: one agent, one user, no login, and
no route that changes permissions or settings. It answers only as `127.0.0.1` or
`localhost`, and never to a page in a browser (a request with an `Origin`).

| Route | What it does |
|---|---|
| `GET /sessions` | the saved conversations, newest first |
| `GET /sessions/{id}` | the conversation as it is kept (the whole context) |
| `DELETE /sessions/{id}` | stop it and forget it |
| `POST /sessions/{id}/messages` `{"text"}` | what the user says; a turn that runs reads it at its next step |
| `GET /sessions/{id}/events` | what happens, as it happens (SSE): every event, then `waiting`, `done`, `stopped` or `failed` |
| `POST /sessions/{id}/approve` `{"call_id", "approve"}` | approve or deny one call, this once |
| `POST /sessions/{id}/answer` `{"call_id", "answers"}` | answer a question (`{"accept", "comment"}` for a plan) |
| `POST /sessions/{id}/stop` | stop the turn that runs, or give up the calls that wait |
| `GET /sessions/{id}/spans` | the turns, newest first, each with its spans (needs `TracingMiddleware`) |
| `GET /sessions/{id}/tasks` | its background tasks and how each is now |
| `POST /sessions/{id}/tasks/stop` `{"type", "id"}` | stop one background task |
| `POST /sessions/{id}/background` | stop waiting for the command the turn runs |

It saves the conversation when each turn ends (a turn cut in the middle is lost),
and watches the background tasks: one that ends starts its own turn. Without a
`store` it keeps them in `~/.max_ai/sessions/<agent name>.db`. With SQLite or
MongoDB each message is a row that is only added: a compaction moves the model's
window and the old messages stay, so the whole conversation can still be read
(`AgentServer.history`). After `HARNESS_SESSION_COMPACTIONS` compactions (5) a
conversation is at its maximum length and takes no new message.

Each route is a thin cover over a method of `AgentServer` (`open`, `send`, `listen`,
`approve`, `answer`, `stop`, `tasks`...), so a host in the same process calls those
and is told the events themselves. `start()` and `close()` are its to call then.

## Configuration

Settings are read from the environment or `.env` (`max_ai/config.py`). The
ones the code uses today:

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY`, `OPENROUTER_API_KEY` | | client keys |
| `TOOL_TIMEOUT_SECONDS` | 360 | most one tool call may run |
| `HARNESS_SUBAGENT_SECONDS` | 360 | most a subagent started with `spawn_agent` may work; at most 600 |
| `HARNESS_PARALLEL_SUBAGENTS` | 3 | subagents of one user that may work at once, in the background too; at most 8 |
| `HARNESS_SANDBOX_SECONDS` | 600 | idle life of a sandbox; must be at least the tool timeout |
| `HARNESS_SANDBOX_IDLE_SECONDS` | 90 | how long a sandbox stays on after a turn that left nothing running |
| `HARNESS_TASK_SECONDS` | 240 | how long a background task may run: then it is stopped, or sleeps with a sandbox that freezes. Also the longest `timeout` a `bash` call may ask for |
| `HARNESS_BACKGROUND_SECONDS` | 60 | how long a turn waits for an MCP call before it goes on in the background |
| `HARNESS_BACKGROUND_CALLS` | 5 | MCP calls of one user in the background at once; 0: every call is waited for |
| `HARNESS_TASK_WATCH_SECONDS` | 5 | the first wait before a host looks at the background tasks; each next wait is twice as long, up to `HARNESS_TASK_WATCH_MAX_SECONDS` |
| `HARNESS_TASK_WATCH_MAX_SECONDS` | 30 | the longest wait between two looks at the background tasks |
| `HARNESS_TASK_MAX` | 3 | background tasks one session may have running at once |
| `HARNESS_TASK_OUTPUT_CHARS` | 100000 | most that is kept of what a background task prints |
| `HARNESS_RETRY_ATTEMPTS` | 3 | tries per model call |
| `HARNESS_MAX_ITERATIONS` | 50 | model calls one turn may make |
| `HARNESS_PARALLEL_TOOLS` | 8 | read-only calls of one reply that run at once |
| `HARNESS_TOOL_RESULT_SHARE` | 0.015 | share of the context window one tool result may take; a longer one is saved to a file and shown cut |
| `HARNESS_TOOL_RESULT_LINE_CHARS` | 200 | longest line in the saved copy of a long tool result |
| `HARNESS_READ_FILE_LINES` | 250 | lines `read_file` gives in one call at most |
| `HARNESS_TOOLS_MAX_TOKENS` | 20000 | most all loaded tools may take |
| `HARNESS_DEFERRED_TOOLS_MIN_TOKENS` | 5000 | below this, deferred tools are loaded directly |
| `HARNESS_PROMPT_MAX_SHARE` | 0.10 | most of the window the system prompt may take |
| `HARNESS_CUSTOM_PROMPT_MAX_TOKENS` | 1500 | most your prompt layers may take |
| `SUMMARY_MODEL` | empty | OpenRouter model for compaction summaries |
| `HARNESS_MEMORY_AT_COMPACTION` | true | save user facts when messages leave |
| `HARNESS_JUDGE_MODEL` | empty | OpenRouter model that judges calls that would ask, in the mode `auto` |
| `HARNESS_JUDGE_MIN_SAFE`, `HARNESS_JUDGE_SECONDS` | 0.9, 3 | judge threshold and timeout |
| `GITHUB_TOKEN`, `E2B_API_KEY` | | `GitHubSkills`, `E2BSandbox` |
| `MAXAI_ALLOWED_PROVIDERS` | | extra packages `deserialize` may load |

## Status and known gaps

Checked against the code on this branch:

- **Completion gates still have to be connected.**
  `max_ai/capabilities/completion_gate` and `base/completion_gate.py` are
  kept on purpose, but no loop calls them and `Agent` has no `gates`
  argument yet.
- **Quota stores** (`LocalQuotaStore`, `MongoDBQuotaStore`) are used only by
  `BudgetMiddleware(usd_per_week=..., prices=..., store=...)`; nothing else reads them.
- **Claude's thinking does not survive a compaction.** Claude refuses a
  thinking block once the conversation before it changed, so after each
  compaction the blocks of the messages that stay are taken out (their text
  and tool calls stay) and the model thinks again from there.
- **Examples** (`basic/16` to `19` not yet) were run against a real model (DeepSeek through OpenRouter),
  except `examples/basic/12_skills.py`: GitHub's rate limit stops it without
  a token. What is still missing is listed in [pending.md](pending.md).

## Repository map

```text
max_ai/
  agents/           Agent
  base/             contracts: clients, tools, loop, compaction, sandbox, skills, middleware, layers
  core/harness/     rules, permissions, judge, hooks
  core/             messages, events, tool registry and dispatcher, middleware chain, retry
  capabilities/
    clients/        OpenAI, OpenRouter, Anthropic
    loop/react/     ReactLoop
    compaction/     SummaryCompaction, SlidingWindowCompaction
    sandbox/        local, docker, e2b, aca
    skills/         local, github
    memory/         LocalMemory (Markdown files on the host), AzureBlobMemory
    tools/          bash, tasks, files, memory, ask_user, todos, worktree, search/call_tool, read_skill
    stacks/         prompt layers
    mcp/            MCP client
    a2a/            client of other agents
    middleware/     logging, budget, tracing
    session_store/  local, sqlite, mongodb
    quota_store/    local, mongodb (used by BudgetMiddleware)
    knowledge/      LocalKnowledge (one SQLite file)
    completion_gate/  not used by the current loop
  background/       watches the tasks left running
  interface/
    cli/            Textual terminal UI
    server/         the agent over HTTP, and the server of the page
    webui/          the page, for the browser
    a2a/            the agent for other agents
  types/            RunContext and other runtime types
examples/           one idea per file: basic/ and advance/
example-deploy/     whole agents to run from the CLI, one per folder
docker-infra/       MongoDB Atlas Local, MCP server, Langfuse
tests/
```

## Testing

```bash
uv run pytest
uv run pytest -m "not integration"
```

## Roadmap

Planned, not started; order inside a group is not a commitment.

**Gaps to close first**

- Connect completion gates to the loop.

**Milestones**

- **Multi-agent:** an agent starts other agents and gathers their work, on
  the stateless `Agent`.
- **Always-on agent:** an agent that stays up and wakes on a schedule or an
  event, not only on a user message.
- **Any slow call to the background:** today only a bash command can be let
  go while the turn waits for it. A call to an MCP server, or any slow tool,
  should be let go the same way so the work goes on. Where the server runs
  tasks the client only stops waiting; where it does not, the host keeps the
  call open and tells the result when it comes (lost if the program closes).

**Later**

- Native clients for Gemini and Azure OpenAI.
- Optimistic concurrency in session stores.
- Guardrail middleware for PII and prompt injection.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
