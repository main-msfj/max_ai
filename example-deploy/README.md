# Agents to run

Each folder is one whole agent: its code, its data, and what it leaves
behind when it runs (`sessions/`).

| Agent | What it does | Run it |
|---|---|---|
| [coffee-agent/](coffee-agent/README.md) | helps with a coffee shop: calls three agents over A2A, runs code in Docker and sends subagents | `shops.py` first, then `uv run python example-deploy/coffee-agent/agent.py` |
