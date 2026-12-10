# CLI: what is pending after AgentPolicy

Branch `refactor/agent-policy` (2026-12-10). Done: the CLI keeps the user's YAML in
`~/.max_ai/permissions/<agent>/<user>.yml` (folder `700`, file `600`), loads it at
start, and saves it whole after a change of mode, of `/settings` or an "always allow".
A mode set by the policy is not changed from the CLI. `cli(agent)` starts it.

## To decide

- With `LocalSandbox` the model's commands run on the host: they can write the user's
  YAML and give themselves `always-approve`. Options: keep the file outside what
  `LocalSandbox` may touch, or have the policy always ask for a call that names it.

## To delete

- What nobody calls now: `permissions`, `add_permission` and `remove_permission` in
  `base/sandbox.py`, `permit` and `unpermit` in `base/layout/script.py`, and their
  tests. All the sandbox tests, Docker and E2B, run then.

## Later

- Take the handling of events out of `app.py`, onto what `max_ai/server.py` uses.
