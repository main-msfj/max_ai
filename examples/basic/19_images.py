"""An image in what the user says: its bytes, next to the text."""

import asyncio
import io

from PIL import Image

from max_ai.agents import Agent
from max_ai.capabilities.clients.openai import OpenAIChatCompletionClient
from max_ai.core.inputs.image import ImagePart


def red_square() -> bytes:
    """A picture made here, so there is no file to bring: yours may be a photo you read."""
    picture = io.BytesIO()
    Image.new("RGB", (200, 200), "red").save(picture, format="PNG")
    return picture.getvalue()


async def main() -> None:
    agent = Agent(
        name="Assistant",
        description="An assistant that looks at pictures.",
        instructions="Answer briefly.",
        client=OpenAIChatCompletionClient(model="gpt-5.4-nano"),  # a model that can see
    )
    try:
        # Text and images, in the order the model reads them.
        state = await agent.run(["What color is this picture?", ImagePart(data=red_square())])
        print(state.text)
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
