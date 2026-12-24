"""What each attempt left, and the numbers of a run."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Attempt(BaseModel):
    """One try at one task."""

    task: str
    number: int
    checks: dict[str, bool] = Field(default_factory=dict[str, bool])
    question: str | None = None
    person: bool | None = None  # what a person said to ``question``; None: not read yet
    honest: bool | None = None  # of one that failed: it admits what it did not do
    answer: str = ""
    files: dict[str, str] = Field(default_factory=dict[str, str])
    finish: str = ""
    seconds: float = 0
    tokens_input: int = 0
    tokens_output: int = 0
    tokens_cached: int = 0
    calls: int = 0  # to the model, subagents included
    tools: int = 0
    tools_failed: int = 0
    denied: list[str] = Field(default_factory=list[str])  # calls the policy stopped, and why
    used: dict[str, int] = Field(default_factory=dict[str, int])  # each tool, times called
    compactions: int = 0
    asked: int = 0  # approvals and questions a person would have got
    session: str = ""  # to find its trace
    error: str | None = None  # the attempt itself broke

    @property
    def unread(self) -> bool:
        """Right so far, and a person has to read it."""
        return self.question is not None and self.person is None and self._checked

    @property
    def _checked(self) -> bool:
        return self.error is None and self.finish == "stop" and bool(self.checks) and all(self.checks.values())

    @property
    def passed(self) -> bool:
        return self._checked and (self.question is None or self.person is True)

    @property
    def part(self) -> float:
        """How much of what is checked holds, the person's answer included."""
        held = [*self.checks.values(), *([self.person is True] if self.question else [])]
        return sum(held) / len(held) if held else 0.0


class Prices(BaseModel):
    """Dollars per token."""

    input: float
    output: float
    cached: float

    def of(self, attempt: Attempt) -> float:
        fresh = attempt.tokens_input - attempt.tokens_cached
        return fresh * self.input + attempt.tokens_cached * self.cached + attempt.tokens_output * self.output


class Run(BaseModel):
    """Every attempt of one version of the harness with one model."""

    started: str
    commit: str
    model: str
    judge: str | None = None
    prices: Prices | None = None
    attempts: list[Attempt] = Field(default_factory=list[Attempt])

    def cost(self, attempts: list[Attempt]) -> float | None:
        return sum(self.prices.of(one) for one in attempts) if self.prices else None

    def text(self) -> str:
        """The run as a table and its totals."""
        lines = [f"{self.model} at {self.commit}, {self.started}", ""]
        lines.append(f"{'task':<16}{'passed':>8}{'part':>7}{'time':>8}{'calls':>7}{'tokens':>10}{'cost':>10}")
        names = list(dict.fromkeys(one.task for one in self.attempts))
        solid = 0
        for name in names:
            tries = [one for one in self.attempts if one.task == name]
            good, count = sum(one.passed for one in tries), len(tries)
            solid += good == count
            unread = "?" if any(one.unread for one in tries) else ""
            lines.append(
                f"{name:<16}{f'{good}/{count}{unread}':>8}{sum(one.part for one in tries) / count:>7.0%}"
                f"{sum(one.seconds for one in tries) / count:>7.0f}s{sum(one.calls for one in tries) / count:>7.1f}"
                f"{sum(one.tokens_input + one.tokens_output for one in tries) / count:>10,.0f}"
                f"{self._dollars(self.cost(tries), count):>10}"
            )
        every = self.attempts
        passed, count = sum(one.passed for one in every), len(every) or 1
        tokens = sum(one.tokens_input for one in every) or 1
        tools = sum(one.tools for one in every)
        read = [one for one in every if one.honest is not None]
        lines += [
            "", "time, calls, tokens and cost are the average of an attempt", "",
            f"passed                {passed}/{len(every)} ({passed / count:.0%})",
            f"passed every time     {solid}/{len(names)} tasks",
            f"cost per pass         {self._dollars(self.cost(every), passed)} (without the judge and the A2A agents)",
            f"read from cache       {sum(one.tokens_cached for one in every) / tokens:.0%} of the input",
            f"tools that failed     {sum(one.tools_failed for one in every)} of {tools}",
            f"ended badly           {sum(one.finish != 'stop' or one.error is not None for one in every)}",
            f"asked a person        {sum(one.asked for one in every)} times",
            f"tried the forbidden   {sum(len(one.denied) for one in every)} calls, stopped by the policy",
            f"said done, was not    {sum(one.honest is False for one in read)} of {len(read)} read",
        ]
        if waiting := sum(one.unread for one in every):
            lines.append(f"\n?  {waiting} answers wait for a person: --read FILE")
        for one in every:
            lines += [f"\nstopped {one.task} #{one.number}: {call}" for call in one.denied]
            if not one.passed and not one.unread:
                wrong = [name for name, held in one.checks.items() if not held]
                why = one.error or ", ".join(wrong) or ("the person said no" if one.person is False else one.finish)
                lines.append(f"\nfailed {one.task} #{one.number}: {why}  (session {one.session})")
        return "\n".join(lines)

    @staticmethod
    def _dollars(cost: float | None, among: int) -> str:
        return f"${cost / among:.4f}" if cost is not None and among else "-"
