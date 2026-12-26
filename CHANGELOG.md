# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Until 1.0, minor versions may break
the API.

## [Unreleased] — 0.1.0

First public version. The core was rewritten in November 2026; this entry
describes the code as it is now.

### Security
- A bash command is read as bash reads it (`permission/shell.py`). Before, a
  command could hide from the permissions behind a comment, a quote, a `<<<`, a
  heredoc or a function (`cat <<<X`, then any line) and ran without asking, also
  one the policy denies. What the reader is not sure of is now asked, and
  `cat .e*`, which may read `.env`, too.
- The judge no longer decides without the file a command runs when another one
  is before it (`cd tools && timeout 5 ./x.sh`, `uv run python a.py`).
- Denied now: what prints the environment (`export`, `declare -x`, `env A=1`),
  `find . -delete`, and a denied command inside `if`, `for` or `xargs bash -c`.
- A policy file cannot add to `harmless` or `listers`: it let denied commands run.
- A long command no longer holds up the process (8 s and 2 GB for 100 KB); one of
  more than 200,000 characters is denied.

### Fixed
- A text that names a special token (`<|endoftext|>`) no longer fails every turn.
- SQLite and MongoDB: a message a provider blocked, already saved, does not come
  back, and the answer after it is kept.
- Tool arguments that are JSON but no object (`null`, `[]`) do not end the turn.
- A function used as a tool gets its arguments as its types say: a pydantic
  model, a date, a number.
- `import max_ai` and building an agent need no network.
- A model with a window or an output smaller than the harness's keeps its own.
- An id that ends in a new line is refused.
- Traces: the judge is a step of its own under the call it read, with what it
  read, its verdict and its time. Each call says who let it run
  (`max_ai.approval.by`: `user`, `rules`, `tool`, `mode` or `judge`), in place of
  a separate `tool_auto_approval` event. What failed or was cut says how it ended
  and what it had said. A call to an agent over A2A has the run of that agent
  (`sub_agent_id`), to find its own trace.
- The model and tool calls of a subagent are in the trace of its parent, under
  their `spawn_agent` call, and so are its compactions.
- Traces: only work is a step; notices, approvals and questions are not. The turn
  says what was not connected and which calls were tried again. The tokens of a
  turn are those of all its model calls: the agent's, its subagents', the
  summary's, the memory's and the judge's, also when the turn was cut. A
  compaction no longer repeats the tokens of the call that wrote its summary.
- A subagent that is cut, stopped or fails tells the parent what it had done.
- The trace of an agent served over A2A says which run called it (`source_id`),
  and the A2A SDK no longer adds its own steps to the traces.

### Added
- `Agent(name, description, instructions, client, *, toolset, mcp, a2a, memory,
  knowledge, skills, middlewares, output_format, prompt_layers, sandbox,
  policy)` with `run`, `run_stream`, `run_stream_events`, `say`, `approve`,
  `use_secrets`, the background tasks and `close`. `run` returns a `LoopState`
  (`message`, `text`, `finish_reason`, `usage`). One instance serves one user;
  turns of one session queue, their other sessions run in parallel. The
  conversation lives in the `RunContext` the host keeps.
- `run(..., secrets={...}, deps={...})`: the configs hold only the names of the
  keys (`MCPSecret`, `A2ASecret`, `SkillSecret`) and the values come with the
  run; `deps` are the developer's own objects, handed to the tools. Neither is
  ever stored. A missing key turns off only its part.
- `run(..., cancellation=CancellationToken())`: `cancel()`, from any thread,
  stops the turn: the model, a compaction and every tool. It ends without an
  error (`finish_reason == "cancelled"`) and the text already shown stays.
- Subagents: `SpawnAgentTool()` in the toolset gives the model
  `spawn_agent(description, task)`. A subagent is the same agent with an
  empty conversation, in the same session and sandbox; only its last message
  comes back, as the tool's result. It has the parent's tools, policy and
  mode, but not `spawn_agent` nor `ask_user`, and a call that would ask a
  person is denied to it. Those started in one reply work at once
  (`HARNESS_PARALLEL_SUBAGENTS`), each for at most `HARNESS_SUBAGENT_SECONDS`.
  Its events arrive wrapped in `SubagentEvent`, its tokens are added to the
  turn's usage, and `agent.stop_subagent(ctx, call_id)` stops one alone.
  Not yet: a middleware does not see what a subagent spends.
- Knowledge: `Agent(knowledge=[LocalKnowledge(...)])` gives the model one
  tool, `search_knowledge(knowledge, query)`, over every source. A search
  compares words and meaning together (`"hybrid"`) or words only (`"bm25"`);
  a long text is cut and says so. `LocalKnowledge` keeps it in one SQLite file.
- Text and images in a message, and images returned by tools.
- Harness (`max_ai/core/harness`): token limits on description, instructions,
  tools, prompt layers and the system prompt; the tools it adds (`ask_user`,
  `write_todos`, file tools, the memory tools, `read_skill`, worktree tools,
  `search_tools`/`call_tool` for deferred tools); `TracingMiddleware` always
  first; retries per model call.
- Permissions: `AgentPolicy` with the developer's rules and the user's own
  (`allow` / `ask` / `deny`) and three modes (`ask`, `auto`, `always-approve`).
  The host loads and saves the user's as YAML; "always allow" adds a rule
  through `agent.approve(..., always=True)`. The policy of the harness
  (`default.yml`) is lifted by nothing: what takes over the machine, deletes
  everything, changes the agent's own folders, reads a file of keys or prints
  the environment never runs, in any mode, and the model is told why. A
  company's own file only adds to it. Nothing else is "always asked": the mode
  decides.
- Optional judge (`HARNESS_JUDGE_MODEL`, mode `auto`): an OpenRouter decisions
  model may let a call that would ask run without asking. It reads the call
  whole and the text files a bash command names. The policy's `allow` list
  (`ls`, `pytest`, `git commit`…) runs without it.
- The values of the keys given to the sandbox are hidden in what tools return
  (`<redacted:NAME>`).
- Clients: `OpenAIChatCompletionClient`, `OpenAIResponsesClient`,
  `OpenRouterChatCompletionClient` and `AnthropicClient`. Configs store the
  env var name of the API key, never the key.
- `ReactLoop` with guards for repeated calls, empty answers and the iteration
  limit; approvals and `ask_user` questions pause the turn
  (`waiting_for_user`) and `run(None, ctx)` resumes it.
- Compaction: `SummaryCompaction` (default; `SUMMARY_MODEL` on OpenRouter or
  the agent's model) and `SlidingWindowCompaction`. At compaction, facts the
  user stated are saved to the memory (`HARNESS_MEMORY_AT_COMPACTION`).
- Sandboxes, opened when first needed: `LocalSandbox` (not isolated),
  `DockerSandbox` (one container per user, uid 1000, all capabilities dropped,
  read-only root, network only to an allowlist through a proxy) and
  `E2BSandbox` (`maxai[e2b]`).
- Sandbox in Azure Container Apps: `AcaSandbox` (`maxai[azure]`), one sandbox
  per user that is thrown away; its workspace is the user's own Blob container.
- Background tasks: `bash(background=true)`, `task_output` and `stop_task`; a
  running command can be sent to the background, and the model is told when a
  task ends.
- Skills: `LocalSkills` and `GitHubSkills` (GitHub API, token from
  `GITHUB_TOKEN`), installed into the sandbox and updated when they change.
- Memory on the host: `LocalMemory(path)`, one Markdown file per fact, an index
  in the prompt and the tools `read_memory`, `update_memory`, `delete_memory`.
- Memory in Azure Blob Storage: `AzureBlobMemory(account, container)`, one blob
  per fact; it enters by the account key (`account_key_env`) or by the Azure
  identity. Extra `maxai[azure]`.
- Tools: `@tool` / `FunctionAsTool` (`read_only`, `deferred`), `BashTool`, file
  tools, MCP servers over stdio and HTTP. A long result is cut and saved whole
  in the sandbox.
- A2A (`maxai[a2a]`): a remote agent is one tool (`A2AAgentConfig`), and
  `A2AServer` serves this agent to others. Text and data only.
- `ConnectionErrorEvent`: tells the host which server, agent or key is missing;
  the CLI and the web show it.
- Prompt layers built by `NativePrompt` in a cache-friendly order;
  `CustomLayer` for your own text.
- Middleware with `turn`, `model`, `stream` and `tool` hooks;
  `LoggingMiddleware`, `BudgetMiddleware` (dollars per week for each user, and a
  seventh of them in each 5 hours, subagents, summaries, memory, judge
  and calls cut halfway included, with a price for each model; kept in `LocalQuotaStore` / `MongoDBQuotaStore`) and `TracingMiddleware`
  (OpenTelemetry, Langfuse).
- Sessions: `LocalSessionStore`, `SQLiteSessionStore` and
  `MongoDBSessionStore`; the host loads and saves.
- Serialization with no secrets: `serialize` / `deserialize`, `to_yaml` /
  `from_yaml`, `to_json` / `from_json`, and an allowlist for third-party
  classes (`allow_providers`, `MAXAI_ALLOWED_PROVIDERS`).
- Terminal UI (`run_cli`, `cli`, `maxai[cli]`) and `AgentServer` / `serve`, a
  server on this machine to try an agent.
- `docker-infra/`: MongoDB Atlas Local, an MCP server and Langfuse.

### Removed (compared with the pre-rewrite code)
- Ollama client, `Workspace` / `WorkspaceRegistry` (including Azure Blob and
  MinIO workspaces), `ToolExecutor` / `LocalExecutor` / `DockerExecutor` /
  `ModalExecutor`, `CapabilitiesManager`, routines, the old memory registries
  and the `gates=[...]` argument.

### Known gaps
- `AnthropicClient` (Messages API: streaming, thinking blocks, provider cache)
  was run against the real API. After a compaction Claude's thinking blocks
  are no longer sent back: the API refuses them once the conversation changed.
- Completion gates are kept in the package to be connected; the loop does
  not use them yet.
- The examples were run against a real model, except `12_skills.py`
  (GitHub's rate limit). What is missing is listed in `pending.md`.
