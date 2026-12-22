# Runner

One agent to see background tasks working: it starts a slow test suite, keeps
helping while it runs, and reports when it ends.

```sh
uv run python example-deploy/runner/agent.py
```

It needs `OPENROUTER_API_KEY` (the model is `thinkingmachines/inkling-2-mini`);
`EXA_API_KEY` for the web search is optional.

| Write this | What you see |
|---|---|
| `run the tests, and meanwhile search what is new in pytest` | bash asks once, with `in background` in its title; `1 task running` below; the web search goes on; about a minute later `○ Background task 1 result: done, exit code 1` and the agent names the test that failed |
| `/tasks` | while a task runs, the list to stop one; else the tasks of this conversation: number, state, when it started, command |
| `how are the tests going?` | `Task output` with the last lines printed so far |
| `run the tests slowly, 20 seconds each` and then `stop them` | `Stop task`, and the task says `stopped` |
| `make a report on sales` | `slow_report` comes back after a minute as a task on the MCP server; about half a minute later the agent is told and gives the report |
| `make a report on sales that takes 300 seconds`, wait a minute, then `/tasks` | the list of what still runs, bash and MCP together; enter stops the one picked, and no turn starts |
| after stopping it, `how did the report go?` | the agent reads that the task was cancelled |
| `run the tests slowly`, then `/exit`; start again and `/resume` | closing stopped the task; at your next message the agent is told it was stopped |

The pieces behind it: `BashTool` with `background=true`, the `task_output`
and `stop_task` tools that come with it, a local skill (`slow-tests`, a
made-up suite of twelve tests where one fails), an MCP server (Exa), a toy
MCP server of this folder whose tool runs as a task (`slow_mcp.py`) and a
`LocalSandbox`.

With `RUNNER_SANDBOX=e2b` (and `E2B_API_KEY`) the sandbox is a machine in
E2B: leave a slow task running and write nothing, and the machine sleeps with
the task; your next message wakes it and the task goes on. Short times make
it quick to see:

```sh
RUNNER_SANDBOX=e2b HARNESS_TASK_SECONDS=120 HARNESS_SANDBOX_IDLE_SECONDS=60 \
  uv run python example-deploy/runner/agent.py
```

What a run leaves behind (`box/`, `sessions/`) is ignored by git.
