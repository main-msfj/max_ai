"""Memory: facts about the user, kept as Markdown files on this computer and
shown to the model in every new session. Run it twice."""

import asyncio
from pathlib import Path

from max_ai.agents import Agent
from max_ai.capabilities.clients.openai import OpenAIChatCompletionClient
from max_ai.capabilities.memory import LocalMemory
from max_ai.types.run_context import RunContext

ROOT = Path("./local/memory")  # one folder per user, one .md per fact: you can edit them


async def main() -> None:
    agent = Agent(
        name="Assistant",
        description="An assistant that remembers its user.",
        instructions="Keep what the user tells you about themselves, and use it.",
        client=OpenAIChatCompletionClient(model="gpt-5.4-nano"),
        memory=LocalMemory(ROOT),  # saved with update_memory; no sandbox is needed
    )
    try:
        # A new session each time: what is remembered comes from the memory, not the history.
        first = await agent.run("I prefer short answers, in Spanish.", RunContext(user_id="ana"))
        print(first.text)
        later = await agent.run("How do I like my answers?", RunContext(user_id="ana"))
        print(later.text)
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
