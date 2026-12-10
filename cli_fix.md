# CLI: what is pending after AgentPolicy

Branch `refactor/agent-policy` (2026-12-10). The harness no longer keeps the user's
rules or mode in the sandbox: `Agent(policy=AgentPolicy(policy=..., permission=...))`.
The CLI was left as it was, on purpose. This is what it still has to do.

## Broken now

- `max_ai/cli/app.py:527` `_mode()` calls `agent.permission_mode(ctx)`, which is gone.
  It is called when the status line is drawn (`app.py:474`), so the CLI fails at start.
  Read `agent.policy.mode`.
- `app.py:553` and `app.py:1027` call `agent.set_permission_mode(ctx, mode)`, which is gone.
  Set `agent.policy.permission.mode = mode`, then save the user's YAML.

## Works, but on the old place

- `/settings` (`app.py:614-646`) reads and writes the rules with `box.permissions()`,
  `box.add_permission()` and `box.remove_permission()`: the sandbox's `setting.json`.
  The agent no longer reads them from there, so a rule added in `/settings` does nothing.
  Use `agent.policy.permission` (`.allow`, `.ask`, `.deny`, `.add(kind, rule)`,
  `.drop(kind, rule)`), then save.
- "Always allow" in an approval: `agent.approve(..., always=True)` now keeps the rule
  in `agent.policy.permission`. The CLI has to save the YAML after it, or the rule is
  lost when the CLI closes.
- `cli/settings.py:138` checks a hand-written rule with `Permissions().refuses()`: it
  should check with the agent's own policy, `Permissions(agent.policy.policy)`.

## To build

- Load at start: read the user's YAML and give it to the agent
  (`AgentPolicy(permission=text)`; an empty or missing file is a user who chose nothing).
- Save after each change: overwrite the whole file with `agent.policy.permission.to_yaml()`.
- Where: one file per agent and user in the CLI's own folder, with the folder `700`
  and the file `600` like the sessions.
- When the policy sets `mode`, the user's choice does not count: show the mode as
  set by the policy, and do not let Shift+Tab look as if it changed it.
- The mode is now the user's, saved, for all their conversations: the texts that say
  it is "of this conversation" are wrong.

## To decide

- With `LocalSandbox` the model's commands run on the host: they can write the user's
  YAML and give themselves `always-approve`. Before, the mode lived only in memory.
  Options: keep the file outside what `LocalSandbox` may touch, or have the policy
  always ask for a call that names that file (as it does for `setting.json`).

## After the CLI is done

- Delete from the sandbox what nobody will call: `permissions`, `add_permission` and
  `remove_permission` in `base/sandbox.py`, `permit` and `unpermit` in
  `base/layout/script.py`, and their tests. All the sandbox tests, Docker and E2B, run then.
- The web (`max_ai/web/commands.py`, `server.py`) still uses those three: it is ignored for now.

## Tests of the CLI today

Every test that starts the app fails, because the app fails at start (`_mode()`).
Of the 9 files in `tests/cli`, only `test_default_store.py` passes whole; `test_tool_display.py`
passes 15 and fails at the first test that starts the app. Run without `-x`, one of them
hangs: run each file with a time limit until the CLI is fixed. Everything outside `tests/cli`
passes (954 passed, 3 skipped).
