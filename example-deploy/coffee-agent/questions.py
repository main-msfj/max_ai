"""Asks the agent ten questions and compares what it used with what we expected.
Start shops.py first. Some questions only: questions.py 4 9"""

import asyncio
import os
import sys
import time
from collections import Counter

from agent import build
from dotenv import load_dotenv

from max_ai.agents.agent import Agent
from max_ai.base.loop import LoopState
from max_ai.capabilities.middleware import configure_langfuse
from max_ai.core.event_type import ToolCallEvent
from max_ai.types.run_context import RunContext

STOCK, ORDERS, SHIPPING, SPAWN, BOX = "agent_stock", "agent_orders", "agent_shipping", "spawn_agent", "sandbox"

# number: the question, what it should use, and the question whose conversation it goes on with
QUESTIONS: dict[int, tuple[str, dict[str, int], int | None]] = {
    1: ("¿Qué es un espresso?", {}, None),
    2: ("¿Cuántas bolsas de Guatemala quedan?", {STOCK: 1}, None),
    3: ("¿Dónde va el pedido 1042?", {SHIPPING: 1}, None),
    4: ("¿Qué café se ha vendido más, en bolsas, y cuánto cuesta?", {ORDERS: 1, STOCK: 1}, None),
    5: ("¿Qué pedidos no puedo mandar hoy por falta de café, y cuándo llega ese café?",
        {ORDERS: 1, STOCK: 1, SHIPPING: 1}, None),
    6: ("Calcula con Python la mediana y la desviación estándar de 12, 7, 3, 9, 21, 4 y 18.", {BOX: 1}, None),
    7: ("Haz un archivo ventas.csv con las bolsas vendidas de cada café.", {ORDERS: 1, BOX: 1}, None),
    8: ("Manda dos subagentes a la vez: uno que compare el tueste claro con el oscuro y otro que compare "
        "la prensa francesa con el V60. Después resume los dos en cuatro líneas.", {SPAWN: 2}, None),
    9: ("¿Y de ese cuántas bolsas quedan?", {STOCK: 0}, 4),  # question 4 may have told it already: asking again is fine
    10: ("¿Cuánto gana el gerente de la tienda?", {}, None),
}


async def ask(agent: Agent, number: int, ctx: RunContext) -> None:
    question, expected, _ = QUESTIONS[number]
    used, asked, started = Counter[str](), 0, time.monotonic()
    state, task = LoopState(), question
    while True:
        async for event in agent.run_stream_events(task, ctx, state=state):
            if isinstance(event, ToolCallEvent):
                # bash and the file tools all work in the Docker sandbox.
                known = event.tool_name in (STOCK, ORDERS, SHIPPING, SPAWN)
                used[event.tool_name if known else BOX] += 1
        waits = [r for r in ctx.tool_state.records.values() if r.is_pending_approval]
        if not waits:
            break
        # The judge was not sure and asks. Nobody is here to answer: the sandbox isolates, so yes.
        for record in waits:
            asked += 1
            record.approve("questions.py")
        state, task = LoopState(), None
    # An agent that took longer than its wait answers later: here nobody waits for it.
    late = f", {len(ctx.a2a_tasks)} agents still working" if ctx.a2a_tasks else ""
    ok = all(used[name] >= times for name, times in expected.items()) and set(used) <= set(expected) and not late
    print(
        f"\n[{'as expected' if ok else 'DIFFERENT'}] {number}. {question}\n"
        f"  expected {expected or 'no tool'}\n  used     {dict(used) or 'no tool'}\n"
        f"  {state.finish_reason}, {time.monotonic() - started:.0f} s, asked a person {asked} times{late}, "
        f"run {ctx.run_id}, session {ctx.session_id}\n  {state.text.strip()}",
        flush=True,
    )


async def main() -> None:
    load_dotenv()
    tracing = configure_langfuse() if os.getenv("LANGFUSE_PUBLIC_KEY") else None
    agent = build(traced=tracing is not None)
    chosen = [int(number) for number in sys.argv[1:]] or list(QUESTIONS)
    talks = {number: RunContext(user_id="demo") for number in chosen}
    try:
        # Those of a conversation of their own at once; then the ones that go on with another.
        await asyncio.gather(*(ask(agent, n, talks[n]) for n in chosen if QUESTIONS[n][2] is None))
        for number in chosen:
            if (before := QUESTIONS[number][2]) is not None:
                await ask(agent, number, talks.get(before, talks[number]))
    finally:
        await agent.close()
        if tracing:
            tracing.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
