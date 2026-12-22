"""Three agents of a coffee shop, each served over A2A: stock, orders and shipping.
Start them first and leave them running; agent.py calls them."""

import json
import os
import typing as t
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.routing import Mount

from max_ai.agents.agent import Agent
from max_ai.capabilities.clients.openrouter import OpenRouterChatCompletionClient
from max_ai.capabilities.middleware import TracingMiddleware, configure_langfuse
from max_ai.capabilities.session_store.sqlite import SQLiteSessionStore
from max_ai.capabilities.tools import tool
from max_ai.interface.a2a import A2AServer

HERE = Path(__file__).parent
PORT = 8101
MODEL = "deepseek/deepseek-v4.1-flash-1214"
INSTRUCTIONS = "Answer only from what your tool says, short and with its numbers. What it does not say, you do not know."


def read(name: str) -> t.Any:
    return json.loads((HERE / "data" / f"{name}.json").read_text(encoding="utf-8"))


@tool(read_only=True)
def look_at_stock() -> t.Any:
    """Every coffee: its roast, the bags left and the price of one in dollars."""
    return read("stock")


@tool(read_only=True)
def look_at_orders() -> t.Any:
    """Every order: customer, coffee, bags and status (delivered, sent, to send)."""
    return read("orders")


@tool(read_only=True)
def look_at_shipping() -> t.Any:
    """The parcels sent to customers, and the coffee coming from the farms with its date."""
    return read("shipping")


# By its name in the address: what others read about it, and its only tool.
SHOPS = {
    "stock": ("Knows the coffees of the shop: roast, price and how many bags are left now.", look_at_stock),
    "orders": ("Knows the orders: who bought what, how many bags, and which are still to send.", look_at_orders),
    "shipping": ("Knows where a sent order is, and when more coffee arrives from the farms.", look_at_shipping),
}


def main() -> None:
    load_dotenv()
    tracing = configure_langfuse() if os.getenv("LANGFUSE_PUBLIC_KEY") else None
    store = SQLiteSessionStore(HERE / "sessions" / "shops.db")

    # Only this computer may call them: no secret is given.
    servers = {
        name: A2AServer(
            Agent(
                name=name, description=description, instructions=INSTRUCTIONS, toolset=[look],
                client=OpenRouterChatCompletionClient(model=MODEL, app_name="coffee-agent"),
                middlewares=[TracingMiddleware()] if tracing else [],
            ),
            url=f"http://localhost:{PORT}/{name}", store=store, user_id=name,
        )
        for name, (description, look) in SHOPS.items()
    }

    @asynccontextmanager
    async def life(_: Starlette) -> AsyncGenerator[None]:
        yield
        for server in servers.values():
            await server.close()
        if tracing:
            tracing.shutdown()  # sends the spans still waiting

    app = Starlette(routes=[Mount(f"/{name}", server.app) for name, server in servers.items()], lifespan=life)
    uvicorn.run(app, host="127.0.0.1", port=PORT)


if __name__ == "__main__":
    main()
