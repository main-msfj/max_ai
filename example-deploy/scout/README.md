# Scout

One agent to see subagents working: it answers questions about a folder of
notes, and sends subagents to read it when you ask (`spawn_agent`).

```sh
uv run python example-deploy/scout/agent.py
```

It needs `OPENROUTER_API_KEY` (the model is `deepseek/deepseek-v4.1-flash-1214`).
With `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` each turn
is a trace in Langfuse, with the work of each subagent under its `spawn_agent`.

| Write this | What you see |
|---|---|
| `send one agent per team to find what it says about the checkout page` | bash asks once, to copy the notes into the working directory; then one block, `3 agents`, and `agents working` over the prompt; the answer names team and file |
| a click on `3 agents` | one line per subagent with its short title; a click on a line opens its steps, its model calls and its tokens |
| a click on `■ stop` next to one that works | only that subagent stops; the others and the turn go on |
| a click on the bar over the prompt | a window with every subagent of the conversation: its task, its steps and its answer |
| `what do customers ask for that is not planned?` | no subagent: the agent reads the notes itself |

A subagent is this same agent with an empty conversation: it gets the same
tools, sandbox and permissions, but not `spawn_agent` nor `ask_user`. It
knows only the task the agent writes for it, and its last message is the
tool's result. `HARNESS_SUBAGENT_SECONDS` (360, at most 600) is how long one
may work; `HARNESS_PARALLEL_SUBAGENTS` (3, at most 8), how many work at once.

The pieces behind it: `SpawnAgentTool`, `BashTool` and a `LocalSandbox`.

What a run leaves behind (`box/`, `sessions/`) is ignored by git.
