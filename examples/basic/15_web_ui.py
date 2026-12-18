"""The agent in the browser: open http://127.0.0.1:8765. Needs OPENROUTER_API_KEY."""

from pathlib import Path

from dotenv import load_dotenv

from max_ai.agents import Agent
from max_ai.capabilities.clients.openrouter import OpenRouterChatCompletionClient
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.session_store import LocalSessionStore
from max_ai.capabilities.tools.bash import BashTool
from max_ai.interface.server import serve_web

load_dotenv()  # OPENROUTER_API_KEY from .env
ROOT = Path("./local/web")
ROOT.mkdir(parents=True, exist_ok=True)

agent = Agent(
    name="Assistant",
    description="An assistant that works with files.",
    instructions="Answer briefly. Ask the user when something is unclear, and plan longer tasks first.",
    client=OpenRouterChatCompletionClient(model="deepseek/deepseek-v4.1-flash-1214", app_name="max_ai_examples"),
    toolset=[BashTool()],  # bash asks for your approval in the page
    sandbox=LocalSandbox(root=str(ROOT / "box")),  # the files you see in the Files panel
)
serve_web(agent, store=LocalSessionStore(ROOT / "sessions"))
