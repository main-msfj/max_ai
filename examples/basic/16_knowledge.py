"""Knowledge: texts of yours that the agent can search. Needs OPENAI_API_KEY and
maxai[embeddings]: a small local model, downloaded the first time."""

import asyncio

from max_ai.agents import Agent
from max_ai.capabilities.clients.openai import OpenAIChatCompletionClient
from max_ai.capabilities.knowledge import LocalKnowledge


async def main() -> None:
    # The model reads the name and the description to know when to search here.
    kb = LocalKnowledge("hr_policies", "Vacation and expense rules of the company.", "./local/knowledge.sqlite3")
    # One rule per add: a long text is not split for you.
    await kb.add("Vacation is asked for in the HR portal, two weeks ahead.", {"file": "vacation.md"})
    await kb.add("Meals on a trip are paid up to 30 euros a day.", {"file": "expenses.md"})

    agent = Agent(
        name="Assistant",
        description="Answers questions about the company.",
        instructions="Search the knowledge before you answer, and name the file.",
        client=OpenAIChatCompletionClient(model="gpt-5.4-nano"),
        knowledge=[kb],  # the model gets the tool search_knowledge
    )
    try:
        state = await agent.run("How much can I spend on food when I travel?")
        print(state.text)
    finally:
        await agent.close()
        await kb.disconnect()  # the agent does not close it: several may share one


if __name__ == "__main__":
    asyncio.run(main())
