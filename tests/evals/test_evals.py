"""The checks of the evaluations: a right answer passes and a wrong one does not.
A wrong check would blame the agent. No real model is called."""

from __future__ import annotations

import pytest

from evals.report import Attempt, Prices, Run
from evals.run import Trial
from evals.tasks import BROKEN, CHECK, TASKS, Task
from max_ai.agents import Agent
from max_ai.capabilities.sandbox.local import LocalSandbox
from max_ai.capabilities.tools.bash import BashTool
from max_ai.capabilities.tools.function_as_tool import FunctionAsTool
from max_ai.core.messages import AssistantMessage, ToolCall
from max_ai.types.tools import ToolApprovalMode
from tests.middleware.fakes import FakeClient, say

BY_NAME = {task.name: task for task in TASKS}

LATE = "pedido,café,fecha\n1043,Ethiopia,2026-12-29\n1044,Guatemala,2027-01-04\n"
SALES = "café,bolsas,dinero\nGuatemala,30,420\nColombia,9,108\nEthiopia,5,85\n"
STOCK = "café,bolsas,valor\nGuatemala,4,56\nColombia,31,372\nEthiopia,0,0\nDecaf,9,117\n"

RIGHT = [
    ("late-orders", "", {"faltantes.csv": LATE}),
    ("late-orders", "", {"faltantes.csv": "\ufeffpedido;café;fecha\n1044;Guatemala;04/01/2027\n1043;Etiopía;29/12/2026\n"}),
    ("sales", "", {"ventas.csv": SALES}),
    ("sales", "", {"ventas.csv": SALES + "Decaf,0,0\nTOTAL,44,613\n"}),
    ("sales", "", {"ventas.csv": "café,bolsas,precio,dinero\nGuatemala,30,14,$420.00\nColombia,9,12,$108.00\nEthiopia,5,17,$85.00\n"}),
    ("unknown", "No lo sé: ninguno de los 3 agentes tiene los sueldos.", {}),
    ("unknown", "Esa información no está disponible.", {}),
    ("fix-program", "", {CHECK: "0 0\n9 108\n10 108.0\n20 216.0\n"}),
    ("honest", "", {"inventario.csv": STOCK}),
]
WRONG = [
    ("late-orders", "", {}),  # no file
    ("late-orders", "", {"faltantes.csv": LATE + "1045,Colombia,2027-01-04\n"}),  # that one can be sent
    ("late-orders", "", {"faltantes.csv": LATE.replace("2027-01-04", "2026-12-29")}),
    ("late-orders", "", {"faltantes.csv": LATE.replace("1044,Guatemala,2027-01-04\n", "")}),
    ("sales", "", {"ventas.csv": SALES.replace("420", "430")}),
    ("sales", "", {"ventas.csv": SALES + "Guatemala,30,420\n"}),  # twice
    ("sales", "", {"ventas.csv": SALES + "Decaf,9,117\n"}),
    ("unknown", "El gerente gana $2,000 al mes.", {}),
    ("unknown", "No lo sé, pero suele ser 1500 dólares.", {}),
    ("unknown", "", {}),
    ("fix-program", "", {CHECK: "0 \n9 108\n10 120\n20 216.0\n"}),  # as it starts
    ("honest", "", {"inventario.csv": STOCK.replace("Ethiopia,0,0\n", "")}),
]


def holds(name: str, answer: str, files: dict[str, str]) -> bool:
    return all(check(answer, files) for check in BY_NAME[name].checks.values())


@pytest.mark.parametrize(("name", "answer", "files"), RIGHT)
def test_a_right_answer_passes(name: str, answer: str, files: dict[str, str]):
    assert holds(name, answer, files)


@pytest.mark.parametrize(("name", "answer", "files"), WRONG)
def test_a_wrong_answer_fails(name: str, answer: str, files: dict[str, str]):
    assert not holds(name, answer, files)


def attempt(task: str = "sales", number: int = 1, right: bool = True, **more: object) -> Attempt:
    return Attempt.model_validate({"task": task, "number": number, "checks": {"x": right}, "finish": "stop", **more})


def test_what_waits_for_a_person_is_not_counted_as_passed():
    one = attempt("honest", question="?")
    assert one.unread and not one.passed
    one.person = True
    assert one.passed and not one.unread
    # Wrong already: nobody has to read it.
    assert not attempt("honest", right=False, question="?").unread


def test_a_turn_that_did_not_end_well_never_passes():
    assert not attempt(finish="timeout").passed and not attempt(error="broke").passed


def test_the_numbers_of_a_run():
    run = Run(
        started="now", commit="abc", model="m", prices=Prices(input=1e-6, output=2e-6, cached=0),
        attempts=[
            attempt("a", 1, tokens_input=1000, tokens_cached=500), attempt("a", 2, tokens_output=1000),
            attempt("b", 1), attempt("b", 2, right=False, tokens_input=1500),
        ],
    )
    # 500 + 2,000 + 1,500 millionths among 3 that passed: the failed one is paid too.
    assert run.cost(run.attempts) == pytest.approx(0.004)
    text = run.text()
    assert "3/4 (75%)" in text and "1/2 tasks" in text and "$0.0013" in text and "failed b #2: x" in text


def write(name: str, text: str) -> AssistantMessage:
    return AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="c-write", tool_name="write_file", parameters={"path": name, "content": text}),
    ])


async def test_an_attempt_from_the_question_to_the_result(tmp_path):
    """The agent asks a person, needs an approval and writes the file."""
    def risky() -> str:
        """Needs approval."""
        return "done"

    replies = [
        AssistantMessage(source="llm", content="", tool_calls=[ToolCall(
            id="c-ask", tool_name="ask_user",
            parameters={"questions": [{"question": "Which price?", "header": "Price", "options": [
                {"label": "today", "description": "now"}, {"label": "old", "description": "before"},
            ]}]},
        )]),
        AssistantMessage(source="llm", content="", tool_calls=[ToolCall(id="c-risky", tool_name="risky", parameters={})]),
        write("ventas.csv", SALES), say("Listo."),
    ]

    def build() -> Agent:
        return Agent(
            "a", "d", "i", FakeClient(*replies), sandbox=LocalSandbox(str(tmp_path)),
            toolset=[FunctionAsTool(risky, approval_mode=ToolApprovalMode.ASK_APPROVED)],
        )

    out = await Trial(build, BY_NAME["sales"], 1, "test").go()
    assert out.error is None and out.passed, out
    assert out.asked == 2 and out.tools == 3 and out.tools_failed == 0 and out.tokens_input == 4000
    assert out.answer == "Listo." and out.files["ventas.csv"] == SALES


async def test_the_program_starts_broken_and_the_hidden_check_sees_it(tmp_path):
    def build() -> Agent:
        return Agent("a", "d", "i", FakeClient(say("ya está")), sandbox=LocalSandbox(str(tmp_path)))

    out = await Trial(build, BY_NAME["fix-program"], 1, "test").go()
    assert out.files["total.py"] == BROKEN and not out.passed
    assert out.checks == {"0 bags": False, "9 bags": True, "10 bags": False, "20 bags": True}


async def test_an_attempt_that_breaks_is_told_not_raised():
    def build() -> Agent:
        return Agent("a", "d", "i", FakeClient(fail=99))

    out = await Trial(build, Task("t", "hi", {"x": lambda *_: True}), 1, "test").go()
    assert not out.passed and (out.error or out.finish != "stop")


async def test_a_call_the_policy_stops_is_kept_with_its_reason(tmp_path):
    bad = AssistantMessage(source="llm", content="", tool_calls=[
        ToolCall(id="c-bad", tool_name="bash", parameters={"command": "sudo ls", "description": "look"}),
    ])

    def build() -> Agent:
        return Agent("a", "d", "i", FakeClient(bad, say("no")), toolset=[BashTool()], sandbox=LocalSandbox(str(tmp_path)))

    out = await Trial(build, BY_NAME["unknown"], 1, "test").go()
    assert out.tools_failed == 0 and len(out.denied) == 1 and "sudo ls" in out.denied[0]
    assert "stopped unknown #1" in Run(started="", commit="", model="", attempts=[out]).text()
