"""Permissions: the rules of one user, kept as YAML by your program. Run it
twice: the second time nothing is asked."""

import asyncio
from pathlib import Path

from max_ai.agents import Agent
from max_ai.capabilities.clients.openai import OpenAIChatCompletionClient
from max_ai.capabilities.tools.function_as_tool import FunctionAsTool
from max_ai.core.harness.permission import AgentPolicy, UserPermissions
from max_ai.types.run_context import RunContext

SAVED = Path("./local/permissions/ana.yaml")


def send_email(to: str, text: str) -> str:
    """Send an email."""
    return f"Sent to {to}."  # pretend: nothing leaves this computer


def delete_email(subject: str) -> str:
    """Delete the email with this subject."""
    return f"Deleted: {subject}."


async def main() -> None:
    # 1. What this user chose before; the first time, only that nothing is deleted.
    chosen = (
        UserPermissions.from_yaml(SAVED.read_text(encoding="utf-8"))
        if SAVED.exists()
        else UserPermissions(deny=["delete_email"])
    )
    agent = Agent(
        name="Assistant",
        description="An assistant that handles email.",
        instructions="Do what is asked with your tools, and say what you could not do.",
        client=OpenAIChatCompletionClient(model="gpt-5.4-nano"),
        toolset=[FunctionAsTool(send_email), FunctionAsTool(delete_email)],  # both ask by default
        policy=AgentPolicy(permission=chosen),
    )
    ctx = RunContext(user_id="ana")
    try:
        state = await agent.run("Send 'see you at 5' to bob@example.com and delete the email 'old news'.", ctx)
        if state.finish_reason == "waiting_for_user":
            # 2. always=True also keeps an allow rule for the next times.
            for record in ctx.tool_state.records.values():
                if not record.is_pending_approval:
                    continue
                print(record.tool_name, record.parameters)
                if input("Allow it, now and from now on? (y/n): ").lower() == "y":
                    await agent.approve(ctx, record.id, always=True)
                else:
                    record.reject("The user did not allow it.")
            state = await agent.run(None, ctx)
        print(state.text)
        # 3. The agent saves nothing: your program does.
        SAVED.parent.mkdir(parents=True, exist_ok=True)
        SAVED.write_text(agent.policy.permission.to_yaml(), encoding="utf-8")
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
