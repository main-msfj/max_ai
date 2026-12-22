# Agents to run

Each folder is one whole agent: its code, its skills, its data, and what it
leaves behind when it runs (`box/`, its sandbox, and `sessions/`).

| Agent | What it does | Run it |
|---|---|---|
| [bookkeeper/](bookkeeper/README.md) | closes the month of a small business: a web page and an Excel workbook | `uv run python example-deploy/bookkeeper/agent.py` |
| [runner/](runner/README.md) | runs a slow test suite in the background and keeps helping meanwhile | `uv run python example-deploy/runner/agent.py` |
| [everything/](everything/README.md) | helps with a coffee shop: calls three agents over A2A, runs code in Docker and sends subagents | `shops.py` first, then `uv run python example-deploy/everything/agent.py` |
| [scout/](scout/README.md) | answers questions about a folder of notes, and sends subagents to read it when asked | `uv run python example-deploy/scout/agent.py` |
