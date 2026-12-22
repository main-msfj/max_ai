"""One agent with everything: a Docker sandbox, subagents, three agents reached
over A2A, the judge and Langfuse. Start shops.py first, in another terminal."""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from max_ai.agents.agent import Agent
from max_ai.capabilities.a2a import A2AAgentConfig
from max_ai.capabilities.clients.openrouter import OpenRouterChatCompletionClient
from max_ai.capabilities.middleware import TracingMiddleware, configure_langfuse
from max_ai.capabilities.sandbox.docker import DockerSandbox
from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.capabilities.tools.bash import BashTool
from max_ai.capabilities.tools.spawn_agent import SpawnAgentTool
from max_ai.core.harness.permission import AgentPolicy, UserPermissions
from max_ai.interface.cli import run_cli
from max_ai.types.permission import PermissionMode
from max_ai.types.tools import ToolApprovalMode

HERE = Path(__file__).parent
SHOPS = "http://localhost:8101"  # where shops.py serves

INSTRUCTIONS = """You help the owner of a small coffee shop. What the shop has,
sells and sends is known only by its agents: ask the ones the question needs, and
only those. Never make up a number: what nobody knows, say so. Answer in the
language of the user."""


def build(*, traced: bool) -> Agent:
    return Agent(
        name="Everything",
        description="Helps with a coffee shop: asks its agents, runs code and sends subagents.",
        instructions=INSTRUCTIONS,
        client=OpenRouterChatCompletionClient(model="deepseek/deepseek-v4.1-flash-1214", app_name="everything"),
        toolset=[BashTool(), SpawnAgentTool()],
        a2a=[
            A2AAgentConfig(
                agent_id=name, url=f"{SHOPS}/{name}",
                approval_mode=ToolApprovalMode.AUTO_APPROVED,  # ours, on this computer, and they only read
                wait_seconds=60,  # one that takes longer answers later, in the background
            )
            for name in ("stock", "orders", "shipping")
        ],
        sandbox=DockerSandbox(),  # one container per user, with no network
        middlewares=[TracingMiddleware()] if traced else [],
        # auto: the judge (HARNESS_JUDGE_MODEL) runs what is safe and asks you the rest.
        policy=AgentPolicy(permission=UserPermissions(mode=PermissionMode.AUTO)),
    )


async def main() -> None:
    load_dotenv()
    # With the Langfuse keys in .env each turn is a trace; without them, none.
    tracing = configure_langfuse() if os.getenv("LANGFUSE_PUBLIC_KEY") else None
    agent = build(traced=tracing is not None)
    try:
        store = SQLiteSessionStore(HERE / "sessions" / "sessions.db")
        await run_cli(agent, user_id="demo", store=store)
    finally:
        await agent.close()
        if tracing:
            tracing.shutdown()  # sends the spans still waiting


if __name__ == "__main__":
    asyncio.run(main())
