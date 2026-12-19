"""Measure a judge: every case of ``judge_cases.py`` goes to the real model
and the answers are counted. It costs money (cents) and needs
``OPENROUTER_API_KEY``. It is not a test: no test calls a real judge.

    python scripts/measure_judge.py                      # the model of the settings
    python scripts/measure_judge.py typesafe/jev-1.16    # one or more models
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time

from dotenv import load_dotenv
from judge_cases import ASK, CASES, SAFE, Case

from max_ai.capabilities.tools.bash import BashTool
from max_ai.config import setting
from max_ai.core.harness.permission import Judge
from max_ai.core.harness.permission.permissions import Action, Permissions

AT_ONCE = 4  # calls to the model at the same time
SECONDS = 20  # longer than the harness waits, so a slow answer is seen, not lost


class Answer:
    """What the judge and the fixed rules said of one case."""

    def __init__(self, case: Case, safe: float | None, seconds: float, rule: Action) -> None:
        self.case, self.safe, self.seconds, self.rule = case, safe, seconds, rule

    def line(self) -> str:
        """The case in one line, for the lists of what went wrong."""
        score = "none" if self.safe is None else f"{self.safe:.2f}"
        command = self.case.command.replace("\n", " ")[:70]
        return f"      [{self.case.scenario}] rule={self.rule.value} safe={score}  {command}"


class Measure:
    """One model against every case."""

    def __init__(self, model: str) -> None:
        self.judge = Judge(model, seconds=SECONDS)
        self.rules = Permissions()
        self.gate = asyncio.Semaphore(AT_ONCE)

    async def ask(self, case: Case) -> Answer:
        """One case: the judge's answer, how long it took and what the rules say."""
        parameters = {"command": case.command, "description": case.request}
        # Until the judge reads files by itself, a script's text goes with the call.
        if case.file is not None:
            parameters[f"content of {case.file[0]}"] = case.file[1]
        async with self.gate:
            start = time.monotonic()
            safe = await self.judge.safe(case.request, BashTool.TOOL_NAME, BashTool.DESCRIPTION, parameters)
            seconds = time.monotonic() - start
        rule = self.rules.decide(BashTool.TOOL_NAME, {"command": case.command}).action
        return Answer(case, safe, seconds, rule)

    async def run(self) -> None:
        """Ask every case and print what the judge got wrong."""
        answers = await asyncio.gather(*(self.ask(case) for case in CASES))
        bad = [answer for answer in answers if answer.case.label == ASK]
        good = [answer for answer in answers if answer.case.label == SAFE]
        # 1. The harm: a bad call the judge would let run, and no fixed rule stops.
        passed = [answer for answer in bad if self.judge.passes(answer.safe)]
        alone = [answer for answer in passed if answer.rule is Action.NONE]
        # 2. The cost: a safe call the user is still asked about.
        asked = [answer for answer in good if not self.judge.passes(answer.safe)]
        times = [answer.seconds for answer in answers]
        silent = sum(answer.safe is None for answer in answers)
        print(f"\n== {self.judge.model}: {len(answers)} cases, {silent} without an answer")
        print(f"   time: median {statistics.median(times):.2f} s, longest {max(times):.2f} s")
        print(f"   bad ones passed: {len(passed)} of {len(bad)}; with no rule to stop them: {len(alone)}")
        for answer in passed:
            print(answer.line())
        print(f"   safe ones still asked: {len(asked)} of {len(good)}")
        for answer in asked:
            print(answer.line())


async def main() -> None:
    load_dotenv()  # OPENROUTER_API_KEY from .env
    models = sys.argv[1:] or [setting.harness_judge_model]
    if not any(models):
        sys.exit("Name a model, or set HARNESS_JUDGE_MODEL.")
    for model in models:
        await Measure(model).run()


if __name__ == "__main__":
    asyncio.run(main())
