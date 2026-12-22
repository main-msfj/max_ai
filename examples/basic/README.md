# Basic examples

| File | What it shows | Needs besides `OPENAI_API_KEY` |
|---|---|---|
| `01_basic_agent.py` | the smallest agent | |
| `02_openrouter_agent.py` | OpenRouter with fallback models | `OPENROUTER_API_KEY` instead |
| `03_function_tools.py` | a Python function as a tool | |
| `04_tool_approval.py` | a tool that waits for the user, and going on after | |
| `05_sessions.py` | saving a conversation and continuing it (run it twice) | |
| `06_structured_output.py` | an answer that follows a Pydantic model | |
| `07_streaming.py` | the answer as it is written | |
| `08_middleware_and_tracing.py` | logging and OpenTelemetry traces | |
| `09_concurrent_runs.py` | one agent, two conversations of its user at once | |
| `10_local_sandbox.py` | a sandbox, its files and `BashTool` | |
| `11_memory.py` | facts about the user kept between sessions | |
| `12_skills.py` | a skill installed from GitHub | `GITHUB_TOKEN` if GitHub answers 403 |
| `13_mcp_tools.py` | tools from an MCP server, with its secret | `EXA_API_KEY` |
| `14_full_agent.py` | most pieces together | |
| `15_web_ui.py` | the agent in the browser: approvals, questions, plans, files | `OPENROUTER_API_KEY` instead |
| `16_knowledge.py` | texts of yours the agent searches | `maxai[embeddings]` |
| `17_permissions.py` | a user's allow and deny rules, saved as YAML (run it twice) | |
| `18_cancel_turn.py` | stopping a turn and going on | |
| `19_images.py` | an image in what the user says | |

`01` to `15` were run against a real model (DeepSeek through OpenRouter),
except `12_skills.py`: GitHub's rate limit stops it without a token. `16` to
`19` have not been run against a real model yet.

Subagents and calling other agents (A2A) are shown by whole agents:
[scout](../../example-deploy/scout/README.md) and
[everything](../../example-deploy/everything/README.md).
