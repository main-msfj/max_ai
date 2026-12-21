"""A scout: answers questions about a folder of notes, and can send subagents to
read it. Try: "send one agent per team to find what it says about the checkout page"."""

import asyncio
from pathlib import Path

from dotenv import load_dotenv

from max_ai.agents.agent import Agent
from max_ai.capabilities.clients.openrouter import OpenRouterChatCompletionClient
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.capabilities.tools.bash import BashTool
from max_ai.capabilities.tools.spawn_agent import SpawnAgentTool
from max_ai.interface.cli import run_cli

HERE = Path(__file__).parent
BOX = HERE / "box"  # the sandbox: the work of each session

INSTRUCTIONS = f"""You answer questions about the notes of a small company.
The notes are text files in {HERE / "data"}, one folder per team: sales,
support and product. When your working directory has no notes folder, copy
them there first: cp -r {HERE / "data"} notes. Name the team and the file
behind each point of your answer."""


async def main() -> None:
    load_dotenv()
    BOX.mkdir(exist_ok=True)

    agent = Agent(
        name="Scout",
        description="Answers questions about a folder of notes, alone or with subagents.",
        instructions=INSTRUCTIONS,
        client=OpenRouterChatCompletionClient(model="deepseek/deepseek-v4.1-flash-1214", app_name="scout"),
        # spawn_agent: a subagent is this same agent with an empty conversation.
        toolset=[BashTool(), SpawnAgentTool()],
        sandbox=LocalSandbox(root=str(BOX)),  # this computer: easy to look at, not isolation
    )

    try:
        store = SQLiteSessionStore(HERE / "sessions" / "sessions.db")
        await run_cli(agent, user_id="demo", store=store)
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
