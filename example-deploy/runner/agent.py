"""A test runner: starts a slow test suite in the background and keeps helping
meanwhile. Try: "run the tests, and meanwhile search what is new in pytest"."""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from max_ai.agents.agent import Agent
from max_ai.base import MCPSecret
from max_ai.capabilities.clients.openrouter import OpenRouterChatCompletionClient
from max_ai.capabilities.mcp import HTTPServerConfig, StdioMCPServerConfig
from max_ai.capabilities.sandbox.e2b import E2BSandbox
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.capabilities.skills import LocalSkills
from max_ai.capabilities.tools.bash import BashTool
from max_ai.interface.cli import run_cli
from max_ai.types.tools import ToolApprovalMode

HERE = Path(__file__).parent
BOX = HERE / "box"  # the sandbox: the work of each session, the skills and the tasks

INSTRUCTIONS = """You help a developer with their project.
A command that may take a minute or more runs in the background: say it
started and go on with what else was asked. When you are told it ended, report
its result. Look things up on the web when asked. A report is made with
slow_report: it takes a while, so say it started and go on."""


async def main() -> None:
    load_dotenv()
    BOX.mkdir(exist_ok=True)

    agent = Agent(
        name="Runner",
        description="Runs slow commands in the background and keeps helping meanwhile.",
        instructions=INSTRUCTIONS,
        client=OpenRouterChatCompletionClient(
            model="openai/gpt-6.3-astra", app_name="runner", 
            fallback_models=["meta/muse-ember-1.1:free"]
        ),
        toolset=[BashTool()],  # with it come task_output and stop_task
        mcp=[
            # Web search. The config keeps only the name of its key.
            HTTPServerConfig(
                server_id="exa",
                url="https://mcp.exa.ai/mcp",
                secret=MCPSecret(type="api_key", header="x-api-key", keys=["EXA_API_KEY"]),
                approval_mode=ToolApprovalMode.AUTO_APPROVED,
            ),
            # A toy server of this folder: its one tool runs as a task on the server.
            StdioMCPServerConfig(
                server_id="reports",
                command=sys.executable,
                args=[str(HERE / "slow_mcp.py")],
                approval_mode=ToolApprovalMode.AUTO_APPROVED,
            ),
        ],
        skills=LocalSkills(str(HERE / "skills"), ["slow-tests"]),
        # This computer: easy to look at, not isolation. RUNNER_SANDBOX=e2b: a
        # machine in E2B, where a task sleeps with the sandbox and goes on later.
        sandbox=E2BSandbox() if os.getenv("RUNNER_SANDBOX") == "e2b" else LocalSandbox(root=str(BOX)),
    )

    try:
        # Every turn is saved in one database file; /resume continues one.
        store = SQLiteSessionStore(HERE / "sessions" / "sessions.db")
        await run_cli(
            agent, user_id="demo", store=store,
            secrets={"EXA_API_KEY": os.getenv("EXA_API_KEY")},  # this program gives the keys
        )
    finally:
        await agent.close()  # stops the tasks still running


if __name__ == "__main__":
    asyncio.run(main())
