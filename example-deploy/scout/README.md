# Scout

One agent to see helpers working: it answers questions about a folder of
notes, and sends helpers to read it when you ask (`spawn_agent`).

```sh
uv run python example-deploy/scout/agent.py
```

It needs `OPENROUTER_API_KEY` (the model is `deepseek/deepseek-v4.1-flash-1214`).

| Write this | What you see |
|---|---|
| `send one agent per team to find what it says about the checkout page` | bash asks once, to copy the notes into the working directory; then three `Agent` blocks, one per team, and `agents working` over the prompt; the answer names team and file |
| a click on an `Agent` block | it opens to the helper's steps, which follow it while it works |
| a click on the bar over the prompt | a window with every helper of the conversation: its task, its steps and its answer |
| `what do customers ask for that is not planned?` | no helper: the agent reads the notes itself |

A helper is this same agent with an empty conversation: it gets the same
tools, sandbox and permissions, but not `spawn_agent` nor `ask_user`. It
knows only the task the agent writes for it, and its last message is the
tool's result. `HARNESS_HELPER_SECONDS` (360, at most 600) is how long one
may work.

The pieces behind it: `SpawnAgentTool`, `BashTool` and a `LocalSandbox`.

What a run leaves behind (`box/`, `sessions/`) is ignored by git.
