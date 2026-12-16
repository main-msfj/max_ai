# The time of the sandbox while a background task runs

Built on `feat/task-time`, 2026-12-13. This note says what the rule is, what
was measured, and what is still open.

## The rule (Marvin's)

1. A conversation with no pending task does not open the sandbox and does
   not touch its time.
2. A task left at the end of a turn may run `HARNESS_TASK_SECONDS` (240 s).
   One that does not end in that time is stopped (`cap`) and the model is
   told.
3. The watcher looks after 5, 10 and 20 s, then every
   `HARNESS_TASK_WATCH_MAX_SECONDS` (30 s), until the task time has passed.
   A task that ends at 1 min 10 s is seen at most 30 s later.
4. One number for everything that runs in the sandbox: a `bash` that is
   waited for may ask for `HARNESS_TASK_SECONDS` at most (it was 600 s, fixed
   in the tool). So no command outlives the time the sandbox stays on, and a
   command sent to the background already has the right limit.
5. The sandbox has its own idle time (`HARNESS_SANDBOX_IDLE_SECONDS`, 90 s),
   apart from the task time.
6. `freeze`, an attribute of every sandbox, False by default. With
   `E2BSandbox(freeze=True)` a task has no limit of its own: it sleeps when
   the machine is paused and goes on when a command wakes it.

## Who tells the sandbox, `Agent._keep`

```
end of a turn that used the sandbox
 |- no session of the user has or had tasks   -> nothing
 |- this session left tasks                   -> keep(task seconds + one look of the watcher)
 `- its tasks ended
       |- another turn of the user is at work  -> nothing now; that turn gives it back
       |- another session still has a task     -> nothing (that one's time stands)
       `- none has                             -> keep(idle seconds)
```

`_kept_until` is kept by user and session. `keep` is followed only by
`E2BSandbox` today.

## What a run on E2B showed (2026-12-13)

| Step | Result |
|---|---|
| `keep(600)`, then a command | the clock stays at 598 s: a command never shortens it |
| `keep(120)` on a paused machine | it wakes, clock at 120 s |
| `keep(120)` after the machine was deleted elsewhere | a new machine, without `.agent` or the files |
| a task that writes one line a second, paused 42 s | files kept, same process, it went on from line 11, not from 1 |

So connecting only makes the time longer; only `keep` makes it shorter. A
pause keeps the files and the running processes. Not measured: a pause with
an open network connection, and a pause of hours.

## What is lost

- Before, every turn that used the sandbox ended with `keep(idle)`. Now a
  conversation that never had tasks tells it nothing, so the machine stays
  on whatever time it already had.
- A command can no longer be waited for more than 4 minutes; it was up to
  10. Whoever needs more raises `HARNESS_TASK_SECONDS`.
- With `freeze=False` a long task on E2B is stopped at 240 s, though the
  machine could have kept it asleep.

## Later

**Later, decided 2026-12-13, not built:** the limit goes up to 10 minutes
and the watcher looks all that time, every 10 s, always the same wait. When a look finds the task ended, the
sandbox is turned off then, without waiting for the idle time. A task that
has not ended at 10 minutes is failed.

Talked about for that same work, nothing decided:

- A look in the last 90 s raises the machine's time back to the idle time
  (read in the code, not measured). Ways out: no look in the last 100 s (a
  task ending there is not seen), or the last look turns the sandbox off.
- Marvin's idea: when the turn the watcher starts ends with no task left
  and nobody else uses the sandbox, pause it at once, without the idle
  time. To measure first: how long E2B takes to pause and to wake.

## Decided not to do

- Freezing on Docker (`docker pause`, or `docker checkpoint` with the
  experimental daemon and CRIU). Decided 2026-12-13.

## Open

- `keep` on E2B when the machine was deleted elsewhere: in `edge_cases.md`.
- A second process of the same user (two CLI windows) does not see the
  other's tasks: each agent keeps its own count.
