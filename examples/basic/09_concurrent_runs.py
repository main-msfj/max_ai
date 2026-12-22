"""One agent, two conversations of its user at once: the agent keeps nothing of either.

For another user, build another agent: it holds their keys and permissions."""

import asyncio

from max_ai.agents import Agent
from max_ai.capabilities.clients.openai import OpenAIChatCompletionClient
from max_ai.types.run_context import RunContext


async def main() -> None:
    agent = Agent(
        name="Assistant",
        description="An assistant that answers questions.",
        instructions="Answer briefly.",
        client=OpenAIChatCompletionClient(model="gpt-5.4-nano"),
    )
    trip = RunContext(user_id="ana", session_id="trip")
    recipe = RunContext(user_id="ana", session_id="recipe")
    try:
        states = await asyncio.gather(
            agent.run("Name a city to visit.", trip), agent.run("Name an easy soup.", recipe)
        )
        for ctx, state in zip((trip, recipe), states, strict=True):
            print(ctx.session_id, "->", state.text)
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
