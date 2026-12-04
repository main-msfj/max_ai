"""A toy MCP server to see MCP tasks working: one tool that sleeps and then
says what it did. The call comes back at once as a task (SEP-2663); the
client asks how it goes with ``tasks/get`` and stops it with ``tasks/cancel``."""

import asyncio
import uuid
from collections.abc import Sequence
from typing import Any

from mcp import MCPError
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.extension import Extension, MethodBinding
from mcp.server.mcpserver import MCPServer
from mcp_types import CallToolRequestParams, RequestParams
from pydantic import BaseModel, ConfigDict, Field


class TaskParams(RequestParams):
    model_config = ConfigDict(populate_by_name=True)
    task_id: str = Field(alias="taskId")


class Tasks(Extension):
    """Every tool call runs as a task: started here, asked about later."""

    identifier = "io.modelcontextprotocol/tasks"

    def __init__(self) -> None:
        self.jobs: dict[str, asyncio.Future[HandlerResult]] = {}  # by task id

    async def intercept_tool_call(
        self, params: CallToolRequestParams, ctx: ServerRequestContext[Any, Any], call_next: CallNext
    ) -> HandlerResult:
        # The tool goes on by itself; the client gets the number to ask about it.
        task_id = uuid.uuid4().hex[:6]
        self.jobs[task_id] = asyncio.ensure_future(call_next(ctx))
        return {"resultType": "task", **self.state(task_id)}

    def methods(self) -> Sequence[MethodBinding]:
        return (
            MethodBinding("tasks/get", TaskParams, self.get),
            MethodBinding("tasks/cancel", TaskParams, self.cancel),
        )

    async def get(self, ctx: ServerRequestContext[Any, Any], params: TaskParams) -> HandlerResult:
        return self.state(params.task_id)

    async def cancel(self, ctx: ServerRequestContext[Any, Any], params: TaskParams) -> HandlerResult:
        self.job(params.task_id).cancel()
        return {}

    def job(self, task_id: str) -> asyncio.Future[HandlerResult]:
        if task_id not in self.jobs:
            raise MCPError(-32602, f"unknown task {task_id}")
        return self.jobs[task_id]

    def state(self, task_id: str) -> dict[str, Any]:
        """How a task is, as ``tasks/get`` answers it."""
        job = self.job(task_id)
        state: dict[str, Any] = {"taskId": task_id, "ttlMs": 900_000, "pollIntervalMs": 2000}
        if not job.done():
            return {**state, "status": "working"}
        if job.cancelled():
            return {**state, "status": "cancelled"}
        if job.exception() is not None:
            return {**state, "status": "failed", "error": {"message": str(job.exception())}}
        result = job.result()
        if isinstance(result, BaseModel):
            result = result.model_dump(by_alias=True, mode="json", exclude_none=True)
        return {**state, "status": "completed", "result": result}


server = MCPServer("reports", extensions=[Tasks()])


@server.tool()
async def slow_report(seconds: int = 90, topic: str = "sales") -> str:
    """Write a report that takes ``seconds`` to make. It runs as a task."""
    await asyncio.sleep(seconds)
    return f"The report on {topic} is ready: it took {seconds} seconds to make."


if __name__ == "__main__":
    server.run()
