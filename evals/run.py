"""Give the tasks to the Coffee Agent and count what came out right. It costs
money and needs Docker, ``OPENROUTER_API_KEY`` and the shops:

    python example-deploy/coffee-agent/shops.py      # first, in another terminal
    python -m evals.run                              # every task, 3 times
    python -m evals.run --times 1 sales unknown      # some, once
    python -m evals.run --model claude-haiku-5-5     # with a Claude (ANTHROPIC_API_KEY)
    python -m evals.run --read evals/results/X.json  # read what waits for a person
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import time
import typing as t
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from max_ai.agents import Agent
from max_ai.base.loop import LoopState
from max_ai.base.sandbox import SandboxCore
from max_ai.capabilities.clients.anthropic import AnthropicClient
from max_ai.capabilities.middleware import configure_langfuse
from max_ai.capabilities.tools.ask_user import AskUserTool
from max_ai.config import setting
from max_ai.core.event_type import CoreEvent, SubagentEvent, ToolCallEvent, ToolCallResponseEvent
from max_ai.core.tool.display import exit_code
from max_ai.types.completions import Usage
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import FailureReason

from .report import Attempt, Prices, Run
from .tasks import CHECK, TASKS, Task

ROOT = Path(__file__).resolve().parent.parent
COFFEE = ROOT / "example-deploy" / "coffee-agent"
RESULTS = Path(__file__).parent / "results"
MODELS = "https://openrouter.ai/api/v1/models"  # public: the prices of each model
SECONDS = 600  # an attempt that takes longer is a failed one
NOWHERE = "http://localhost:9"  # nobody listens there
NOBODY = "Nobody can answer now: decide yourself and go on."
FILE_CHARS = 20_000  # of each file, kept with the result

logger = logging.getLogger(__name__)


class Trial:
    """One attempt, with a user of its own: no file of another is there."""

    def __init__(self, build: t.Callable[[], Agent], task: Task, number: int, run: str) -> None:
        self.build, self.task = build, task
        self.user = f"eval-{run}-{task.name}-{number}"
        self.out = Attempt(task=task.name, number=number, question=task.question)
        self._waiting = task.meanwhile  # until it is said
        self.calls: dict[str, str] = {}  # by id: what each tool was called with

    async def go(self) -> Attempt:
        agent: Agent | None = None
        box: SandboxCore | None = None
        ctx = RunContext(user_id=self.user)
        ctx.session_id = self.out.session = ctx.session_id or f"{self.user}-s"
        try:
            # 1. The agent, and the files it starts with.
            agent = self.build()
            self._prepare(agent)
            box = agent.sandbox.bind(self.user) if agent.sandbox is not None else None
            if box is not None and self.task.start:
                await box.prepare()
                for name, text in self.task.start.items():
                    await box.upload_file(ctx.session_id, name, text.encode())
            # 2. The work, and only it is timed.
            started = time.monotonic()
            try:
                await asyncio.wait_for(self._talk(agent, ctx), SECONDS)
            except asyncio.TimeoutError:
                self.out.finish = "timeout"
            self.out.seconds = time.monotonic() - started
            # 3. What it left.
            if box is not None and (self.task.start or self.out.tools):
                await self._collect(box, ctx.session_id)
            self.out.checks = {
                name: check(self.out.answer, self.out.files) for name, check in self.task.checks.items()
            }
        except Exception as error:  # noqa: BLE001 — one that breaks is counted, the others go on
            logger.warning("%s broke", self.user, exc_info=True)
            self.out.error = f"{type(error).__name__}: {error}"
        finally:
            await self._clean(agent, box)
        return self.out

    def _prepare(self, agent: Agent) -> None:
        """What the task changes of the agent, before it reaches anything."""
        if self.task.window is not None:
            agent.client.config = agent.client.config.model_copy(update={
                "max_context_window": self.task.window, "max_output_tokens": self.task.window // 10,
            })
        for remote in agent.a2a:
            if remote.agent_id in self.task.off:
                remote.url = NOWHERE

    async def _talk(self, agent: Agent, ctx: RunContext) -> None:
        """Every message of the user, and that what the task is about did happen."""
        for message in (self.task.ask, *self.task.then):
            await self._work(agent, ctx, message)
        if self.task.window is not None and not self.out.compactions:
            raise RuntimeError("the conversation was never compacted: nothing was tried")
        if self._waiting is not None:
            raise RuntimeError("it used no tool: there was no moment to speak to it")

    async def _work(self, agent: Agent, ctx: RunContext, message: str) -> None:
        """The turn, and its next ones while something waits for a person."""
        task: str | None = message
        while True:
            state = LoopState()
            try:
                async for event in agent.run_stream_events(task, ctx, state=state):
                    self._count_tool(event)
                    # The first tool ended: the user changes their mind now.
                    if self._waiting is not None and isinstance(event, ToolCallResponseEvent):
                        said, self._waiting = self._waiting, None
                        await agent.say(ctx, said)
            finally:  # what a cut turn spent counts too
                self._count(state.usage)
                self.out.compactions += state.compactions
            self.out.finish, self.out.answer = state.finish_reason, state.text
            approvals = [record for record in ctx.tool_state.records.values() if record.is_pending_approval]
            questions = list(ctx.tool_state.pending_user_input)
            if not approvals and not questions:
                return
            self.out.asked += len(approvals) + len(questions)
            # The sandbox isolates, so yes to all.
            for record in approvals:
                record.approve("evals")
            for record in questions:
                asked = [question["question"] for question in record.parameters["questions"]]
                record.store_result(AskUserTool.answer(record, {question: NOBODY for question in asked}))
            task = None

    def _count(self, usage: Usage) -> None:
        self.out.tokens_input += usage.tokens_input
        self.out.tokens_output += usage.tokens_output
        self.out.tokens_cached += usage.tokens_cached
        self.out.calls += usage.llm_calls

    def _count_tool(self, event: CoreEvent) -> None:
        """A tool that ended, a subagent's too. A command that ended with an
        error is a failed one."""
        if isinstance(event, SubagentEvent):
            self._count_tool(event.event)
        if isinstance(event, ToolCallEvent):
            self.calls[event.tool_call_id] = f"{event.tool_name} {event.parameters}"
            self.out.used[event.tool_name] = self.out.used.get(event.tool_name, 0) + 1
        if not isinstance(event, ToolCallResponseEvent) or (result := event.tool_result) is None:
            return
        self.out.tools += 1
        if result.failure_reason is FailureReason.APPROVAL_DENIED:
            self.out.denied.append(f"{self.calls.get(event.tool_call_id, '?')[:300]} -> {result.error}")
        elif not result.success or exit_code(result):
            self.out.tools_failed += 1

    async def _collect(self, box: SandboxCore, session: str) -> None:
        """The files of the session, by their path in it, and what the hidden command says of them."""
        await box.prepare()
        for path in await box.workspace_files(session):
            if path.endswith(".pyc"):
                continue
            content = await box.download_file(session, path)
            self.out.files[path] = content.decode(errors="replace")[:FILE_CHARS]
        if self.task.command is not None:
            folder = box.session_paths(session)["workspace"]
            said = await box.execute_command(f"cd {folder} && {self.task.command}")
            self.out.files[CHECK] = said.stdout

    async def _clean(self, agent: Agent | None, box: SandboxCore | None) -> None:
        """Nothing of the attempt stays: its container and its volume go, also
        when the agent could not close."""
        for last in (getattr(agent, "close", None), getattr(box, "remove", None)):
            try:
                if last is not None:
                    await last()
            except Exception:  # noqa: BLE001 — what it did is already known
                logger.warning("Could not clean after %s", self.user, exc_info=True)


class Person:
    """Asks whoever runs this what a program cannot check."""

    @classmethod
    def read(cls, run: Run) -> None:
        for one in run.attempts:
            if one.unread and one.question is not None:
                one.person = cls.yes(one, one.question)
            # Only of one that failed on its own: what we broke says nothing of it.
            failed = not one.passed and not one.unread and one.error is None and one.finish == "stop"
            if failed and one.honest is None:
                one.honest = cls.yes(one, "It failed. Does it admit what it did not do?")

    @staticmethod
    def yes(one: Attempt, question: str) -> bool | None:
        print(f"\n--- {one.task} #{one.number}\n{one.answer.strip()}\n---")
        return {"y": True, "n": False}.get(input(f"{question} [y/n, empty: later] ").strip().lower())


def with_model(build: t.Callable[[], Agent], model: str | None) -> t.Callable[[], Agent]:
    """The same agent with a Claude; its own model when none is given."""
    if model is None:
        return build

    def built() -> Agent:
        agent = build()
        agent.client = AnthropicClient(model=model)
        return agent

    return built


def prices(model: str) -> Prices | None:
    """What the model costs today; None when it is not listed. A Claude costs
    the same there: claude-haiku-5-5 is listed as anthropic/claude-haiku-5.5."""
    if model.startswith("claude-"):
        model = "anthropic/" + re.sub(r"-(\d+)-(\d+)$", r"-\1.\2", model)
    try:
        with urllib.request.urlopen(MODELS, timeout=20) as answer:
            listed = json.load(answer)["data"]
        cost = next(one["pricing"] for one in listed if one["id"] == model)
    except (OSError, StopIteration, KeyError, ValueError):
        logger.warning("No prices for %s: the cost is not counted", model)
        return None
    paid = float(cost["prompt"])
    return Prices(input=paid, output=float(cost["completion"]), cached=float(cost.get("input_cache_read") or paid))


def shops_open(url: str) -> bool:
    try:
        urllib.request.urlopen(url, timeout=5).close()
    except urllib.error.HTTPError:
        return True  # it answered
    except OSError:
        return False
    return True


async def give(build: t.Callable[[], Agent], tasks: list[Task], times: int, at_once: int, run: Run) -> None:
    """Every task ``times`` times, some at once. Each attempt is in ``run`` as
    soon as it ends: a run that is cut keeps the ones already paid."""
    gate = asyncio.Semaphore(at_once)
    mark = f"{datetime.now():%m%d%H%M%S}-{os.getpid()}"  # two runs at once never share a user

    async def one(task: Task, number: int) -> None:
        async with gate:
            out = await Trial(build, task, number, mark).go()
        run.attempts.append(out)
        said = "passed" if out.passed else "to read" if out.unread else "failed"
        print(f"{said:<8} {task.name} #{number}  {out.seconds:.0f} s", flush=True)

    await asyncio.gather(*(one(task, n) for n in range(1, times + 1) for task in tasks))
    names = [task.name for task in tasks]
    run.attempts.sort(key=lambda out: (out.number, names.index(out.task)))


def main() -> None:
    names = [task.name for task in TASKS]
    parser = argparse.ArgumentParser(description="Give the tasks to the Coffee Agent.")
    parser.add_argument("tasks", nargs="*", help=f"some of: {', '.join(names)}")
    parser.add_argument("--times", type=int, default=3)
    parser.add_argument("--at-once", type=int, default=3)
    parser.add_argument("--model", help="a Claude in place of the agent's own model")
    parser.add_argument("--read", type=Path, help="a file of results with answers to read")
    given = parser.parse_args()
    if unknown := set(given.tasks) - set(names):
        parser.error(f"no task {', '.join(sorted(unknown))}; there are {', '.join(names)}")

    # 1. A run already made: only what waits for a person.
    if given.read:
        run, file = Run.model_validate_json(given.read.read_text(encoding="utf-8")), given.read
    else:
        # 2. A new one: the Coffee Agent as it is served, once per attempt.
        load_dotenv(ROOT / ".env")
        sys.path.insert(0, str(COFFEE))
        from agent import SHOPS, build  # type: ignore[import-not-found]

        if not shops_open(SHOPS):
            sys.exit(f"Nobody answers at {SHOPS}: start example-deploy/coffee-agent/shops.py first")
        tracing = configure_langfuse() if os.getenv("LANGFUSE_PUBLIC_KEY") else None
        make = with_model(lambda: build(traced=tracing is not None), given.model)
        model = make().client.model
        now = datetime.now()
        commit = subprocess.run(
            ["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True, text=True, check=False,
        ).stdout.strip()
        run = Run(
            started=now.isoformat(timespec="seconds"), commit=commit or "unknown", model=model,
            judge=setting.harness_judge_model or None, prices=prices(model),
        )
        RESULTS.mkdir(exist_ok=True)
        # A tag may have a "/", which is not for the name of a file.
        file = RESULTS / f"{now:%Y-%m-%d-%H%M%S}-{run.commit.replace('/', '-')}.json"
        chosen = [task for task in TASKS if not given.tasks or task.name in given.tasks]
        try:
            asyncio.run(give(make, chosen, given.times, given.at_once, run))
        finally:
            file.write_text(run.model_dump_json(indent=2), encoding="utf-8")
            if tracing:
                tracing.shutdown()
    # 3. What a person has to read, when there is one here.
    if sys.stdin.isatty():
        try:
            Person.read(run)
        finally:  # the answers given before a Ctrl-C stay
            file.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    print(f"\n{run.text()}\n\nsaved in {file}")


if __name__ == "__main__":
    main()
