"""A Python function as a tool: it gets its arguments as its types say."""

import typing as t
from datetime import date
from enum import Enum

from pydantic import BaseModel, Field

from max_ai import tool
from max_ai.base.tools import ToolContext
from max_ai.types.run_context import RunContext
from max_ai.types.tool_call import ToolCallRecord


class Color(Enum):
    RED = "red"


class Person(BaseModel):
    name: str
    age: int = 30


got: dict[str, t.Any] = {}


@tool
def keep(
    ctx: ToolContext, person: Person, people: list[Person], day: date, color: Color, count: int,
    note: str | None = None, size: t.Annotated[int, Field(description="How big")] = 3, tags: list[str] = [],
) -> str:
    """Keep what it is given."""
    got.update(locals())
    return person.name


async def run(**parameters: t.Any):
    record = ToolCallRecord(tool_name="keep", parameters=parameters)
    return await keep.execute(record, ToolContext(RunContext(user_id="u")))


async def test_the_function_gets_its_own_types_and_its_defaults():
    result = await run(
        person={"name": "Ana"}, people=[{"name": "Luis", "age": 4}], day="2026-12-22", color="red", count="5",
    )
    assert result.success and result.result == "Ana"
    assert got["person"] == Person(name="Ana") and got["people"] == [Person(name="Luis", age=4)]
    assert (got["day"], got["color"], got["count"]) == (date(2026, 12, 22), Color.RED, 5)
    assert (got["note"], got["size"], got["tags"]) == (None, 3, [])
    assert got["ctx"].run_context.user_id == "u"


async def test_what_does_not_fit_its_types_is_told_and_does_not_run():
    got.clear()
    result = await run(person={"age": 3}, people=[], day="x", color="blue", count=1)
    assert not result.success and "person.name" in result.error and got == {}
