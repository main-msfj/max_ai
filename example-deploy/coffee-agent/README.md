# Coffee Agent

One agent with most of the framework at once. It helps the owner of a small
coffee shop; what the shop has, sells and sends is known only by three other
agents, reached over A2A.

```
        you (CLI)
           |
     [ Coffee Agent ]
      |     |     |
      |     |     +-- A2A --> /stock     what is left and its price
      |     |     +-- A2A --> /orders    who bought what
      |     |     +-- A2A --> /shipping  where it is, what is coming
      |     +-- spawn_agent (subagents)
      +-- bash and files, in Docker
```

Two terminals, from the root of the repository:

```sh
uv run python example-deploy/coffee-agent/shops.py   # the three agents, on port 8101
uv run python example-deploy/coffee-agent/agent.py   # the one you talk to
```

It needs Docker and `OPENROUTER_API_KEY`. `HARNESS_JUDGE_MODEL` turns the judge
on (the agent starts in the mode `auto`); the Langfuse variables, the traces.

| Write this | What it should use |
|---|---|
| `¿Cuántas bolsas de Guatemala quedan?` | one agent: `agent_stock` |
| `¿Qué pedidos no puedo mandar hoy por falta de café, y cuándo llega?` | the three agents |
| `Haz un archivo ventas.csv con las bolsas vendidas de cada café.` | `agent_orders`, then the sandbox |
| `Manda dos subagentes: uno compara tuestes y otro métodos de preparación` | `spawn_agent`, twice |
| `¿Cuánto gana el gerente?` | nothing: nobody knows it, and it says so |

`questions.py` asks ten of these and compares what was used with what was
expected; `questions.py 4 9` asks only those. Nobody is there to answer the
judge's questions, so it approves them: the sandbox has no network.

In Langfuse a call to a served agent is one step: what it was told, what it
answered and its `sub_agent_id`. Search for that id to find the agent's own
trace, with all it did; its `source_id` is the `run_id` of who called it.

What a run leaves behind (`sessions/`) is ignored by git; the sandbox is the
container and the volume `docker-sandbox-demo`.
