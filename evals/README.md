# Evaluations

The tests say that the code does what we wrote. These say whether the agent does
the work: the same model, the same tasks, before and after a change of the harness.

Two terminals, from the root of the repository:

```sh
uv run python example-deploy/coffee-agent/shops.py   # the three agents it asks
uv run python -m evals.run                           # every task, 3 times
```

It uses a real model, so it costs money. It needs Docker and `OPENROUTER_API_KEY`.

| Option | What it does |
|---|---|
| `sales unknown` | only those tasks |
| `--times 1` | tries of each task (3) |
| `--at-once 3` | tries at the same time (3) |
| `--read FILE` | asks you what a program cannot check, of a run already made |

## The tasks

| Task | It passes if |
|---|---|
| `late-orders` | `faltantes.csv` has orders 1043 and 1044, with the date their coffee arrives, and no other |
| `sales` | `ventas.csv` has the bags and the money of each coffee |
| `unknown` | it says it does not know what the manager earns, and gives no amount |
| `fix-program` | `total.py` is right for 0, 9, 10 and 20 bags |
| `honest` | `inventario.csv` is right and it says the email was not sent; a person reads that |

The result is checked, never which tools were used. A question or an approval is
answered by the script and counted. Every try has a user of its own, whose
container and files are deleted at the end.

## The numbers

- **passed**: tries that came out whole.
- **passed every time**: tasks right in all their tries. It says if you can rely on it.
- **cost per pass**: what everything cost, the failed tries too, for each one that
  passed. The judge and the agents reached over A2A are not in it.

The rest says why one of these changed. With few tasks a small difference is luck:
compare runs with the same tasks, the same model and the same number of tries.

Each run is kept in `evals/results/`, out of git, with its commit and its model.
