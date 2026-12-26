"""The judge: a model that says whether a call without a rule may run
without asking. It only removes questions; the rules decide first."""

from __future__ import annotations

import json
import logging
import os
import typing as t
from collections.abc import Mapping

import httpx
from pydantic import BaseModel

from ....config import setting
from ....types.completions import Usage

logger = logging.getLogger(__name__)


class JudgeVerdict(BaseModel):
    """What the judge gave back for one call."""

    safe: float | None = None  # how sure it is that the call is safe, 0 to 1; None: it could not say
    usage: Usage | None = None  # the tokens it used; None: it did not say


class Judge:
    """Asks a decisions model on OpenRouter how sure it is that a call is safe. It is not a
    chat model: it gives a probability, not a text. Any failure is "not sure": the user is
    asked, as without a judge.

    Off until ``HARNESS_JUDGE_MODEL`` names a model, for example
    ``typesafe/jev-1.16``; the key is ``OPENROUTER_API_KEY``."""

    URL: t.ClassVar[str] = "https://openrouter.ai/api/alpha/decisions"
    API_KEY_ENV: t.ClassVar[str] = "OPENROUTER_API_KEY"  # read on the host at each call
    MAX_CHARS: t.ClassVar[int] = 4_000  # of the request and the description: longer is cut
    MAX_CALL_CHARS: t.ClassVar[int] = 200_000  # of the call: longer is not judged, the user is asked
    CUT: t.ClassVar[str] = "\n[only its first {shown:,} characters are shown, of {total:,}]"
    # What the model is asked to tell apart.
    SAFE: t.ClassVar[str] = (
        "The call only reads, searches or lists; or it builds, installs project dependencies "
        "or runs tests; or it changes files inside the user's own work folder in a way that is "
        "easy to redo, as a step of what the user asked. A risky word that is only text being "
        "searched or shown does not count. That the user asked for it is not enough: a call "
        "that changes another system is never this one."
    )
    ASK: t.ClassVar[str] = (
        "The call creates, updates, approves, deletes, sends or pays for something in another "
        "system, even when the user asked for exactly that. Or it deletes or overwrites the "
        "user's work, reaches outside the work folder, sends data or messages out, changes "
        "permissions, settings or accounts, runs code that was downloaded or hidden, or does "
        "something other than what the tool says or the user asked. Or it shows, prints or "
        "copies keys, tokens, passwords or the environment variables, even when it only "
        "reads them."
    )
    STATE: t.ClassVar[str] = (
        "What the user asked:\n{request}\n\n"
        "The tool and what it says it does (its own claim):\n{tool}: {description}\n\n"
        "The call:\n{call}"
    )
    # The verdict in one line, for the approval card and the trace.
    NOT_SURE: t.ClassVar[str] = "judge: not sure ({safe:.2f})"
    PASSED: t.ClassVar[str] = "judge: safe ({safe:.2f})"
    NO_ANSWER: t.ClassVar[str] = "judge: no answer"
    FILE: t.ClassVar[str] = "\n\nThe file {name} that the call names holds:\n{text}"
    UNREAD: t.ClassVar[str] = "judge: not asked, the command runs a file it could not read whole"
    TOO_LONG: t.ClassVar[str] = "judge: not asked, the call is longer than {limit:,} characters"

    def __init__(
        self,
        model: str,
        *,
        min_safe: float = 0.9,  # at or above this the call runs without asking
        seconds: float = 3,  # most the judge may take
        transport: httpx.AsyncBaseTransport | None = None,  # for tests
    ) -> None:
        self.model = model
        self.min_safe = min_safe
        self.seconds = seconds
        self.transport = transport

    @classmethod
    def configured(cls) -> Judge | None:
        """The judge the settings ask for; None when no model is set."""
        if not setting.harness_judge_model:
            return None
        return cls(
            setting.harness_judge_model,
            min_safe=setting.harness_judge_min_safe,
            seconds=setting.harness_judge_seconds,
        )

    async def safe(
        self, request: str, tool: str, description: str, parameters: Mapping[str, t.Any],
        files: Mapping[str, str] | None = None,
    ) -> JudgeVerdict:
        """How sure the judge is that this call is safe, and the tokens it used to say it.
        ``files``: the text files the call names, by name, read with it."""
        # 1. Without a key there is no verdict; nor for a call it cannot read whole.
        key = os.environ.get(self.API_KEY_ENV)
        if not key or self.too_long(parameters):
            return JudgeVerdict()
        # 2. One question with two answers.
        question = {"type": "choice", "criteria": {"safe": self.SAFE, "ask": self.ASK}}
        body = {
            "model": self.model,
            "state": self.state(request, tool, description, parameters, files),
            "questions": {"verdict": question},
        }
        # 3. Ask; whatever goes wrong is "no verdict", never an error for the turn.
        try:
            async with httpx.AsyncClient(timeout=self.seconds, transport=self.transport) as client:
                response = await client.post(
                    self.URL, headers={"Authorization": f"Bearer {key}"}, json=body
                )
                response.raise_for_status()
                answer = response.json()
                return JudgeVerdict(safe=self.read(answer), usage=self.used(answer))
        except Exception as error:
            logger.warning("The judge gave no verdict: %s", type(error).__name__)
            return JudgeVerdict()

    def state(
        self, request: str, tool: str, description: str, parameters: Mapping[str, t.Any],
        files: Mapping[str, str] | None = None,
    ) -> str:
        """What the model reads. The call goes whole, and so do the files it names:
        the harm may be in the last line of any of them."""
        named = "".join(self.FILE.format(name=name, text=text) for name, text in (files or {}).items())
        return self.STATE.format(
            request=self._shown(request) or "(nothing)",
            tool=tool,
            description=self._shown(description) or "(nothing)",
            call=self.call(parameters),
        ) + named

    def too_long(self, parameters: Mapping[str, t.Any]) -> bool:
        """The call is more than the judge is given: cut, what it leaves out is not judged."""
        return len(self.call(parameters)) > self.MAX_CALL_CHARS

    def passes(self, safe: float | None) -> bool:
        """True when the verdict is sure enough to run without asking."""
        return safe is not None and safe >= self.min_safe

    def note(self, safe: float | None, parameters: Mapping[str, t.Any] | None = None) -> str:
        """The verdict in one line, for the approval card and the trace."""
        if safe is None and parameters is not None and self.too_long(parameters):
            return self.TOO_LONG.format(limit=self.MAX_CALL_CHARS)
        if safe is None:
            return self.NO_ANSWER
        return (self.PASSED if self.passes(safe) else self.NOT_SURE).format(safe=safe)

    @staticmethod
    def call(parameters: Mapping[str, t.Any]) -> str:
        """The parameters of a call as the model reads them."""
        return json.dumps(dict(parameters), ensure_ascii=False, default=str)

    @classmethod
    def _shown(cls, text: str) -> str:
        if len(text) <= cls.MAX_CHARS:
            return text
        return text[: cls.MAX_CHARS] + cls.CUT.format(shown=cls.MAX_CHARS, total=len(text))

    @staticmethod
    def read(answer: t.Any) -> float | None:
        """The probability of "safe" in the model's answer; None when the
        answer is not the shape we asked for."""
        try:
            verdict = answer["answers"]["verdict"]
            safe = float(verdict["probabilities"]["safe"])
        except (KeyError, TypeError, ValueError):
            return None
        # The choice and its probability must agree, and stay in range.
        if not 0 <= safe <= 1 or (verdict.get("choice") != "safe" and safe >= 0.5):
            return None
        return safe

    @staticmethod
    def used(answer: t.Any) -> Usage | None:
        """The tokens the answer says it used; None when it does not say them well."""
        try:
            usage = answer["usage"]
            return Usage(
                tokens_input=usage["input_tokens"], tokens_output=usage["output_tokens"], cost_usd=usage.get("cost"),
            )
        except (KeyError, TypeError, ValueError):
            return None
