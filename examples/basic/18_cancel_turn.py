"""Stop a turn while it runs, then go on with the same conversation."""

import asyncio

from max_ai.agents import Agent
from max_ai.base.loop import LoopState
from max_ai.capabilities.clients.openai import OpenAIChatCompletionClient
from max_ai.core.cancellation import CancellationToken
from max_ai.types.run_context import RunContext


async def main() -> None:
    agent = Agent(
        name="Assistant",
        description="An assistant you can stop.",
        instructions="Do what the user asks.",
        client=OpenAIChatCompletionClient(model="gpt-5.4-nano"),
    )
    ctx = RunContext(user_id="ana")
    try:
        # One token per turn. A stop button would call cancel() the same way.
        token, state = CancellationToken(), LoopState()
        asyncio.get_running_loop().call_later(3, token.cancel)
        story = "Write a very long story about a lighthouse."
        async for text in agent.run_stream(story, ctx, state=state, cancellation=token):
            print(text, end="", flush=True)
        print(f"\n[{state.finish_reason}]")  # cancelled, when the story took over 3 seconds

        # What was already shown stayed in the conversation.
        state = await agent.run("Stop there: end it in one sentence.", ctx)
        print(state.text)
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
