"""The agent: where the harness decides how a run is done."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import typing as t
import uuid
import weakref
from collections.abc import AsyncGenerator, Generator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime

from pydantic import BaseModel

from ..background.host import HostTasks
from ..background.task import BackgroundTask, BackgroundType
from ..base.clients import CoreLLMClient
from ..base.component import ComponentBase
from ..base.knowledge import CoreKnowledge
from ..base.layer import CoreLayer
from ..base.loop import LoopState, Stop
from ..base.memory import CoreMemory
from ..base.middleware import CoreMiddleware
from ..base.sandbox import SandboxCore, TaskStatus
from ..base.skills import SkillsCore
from ..base.tools import CoreTool
from ..capabilities.a2a import A2AAgentConfig, A2AClientManager, A2ATool
from ..capabilities.a2a._model import A2ATask
from ..capabilities.mcp import MCPClientManager
from ..capabilities.mcp._model import (
    HTTPServerConfig,
    MCPServerConfig,
    StdioMCPServerConfig,
    serialize_mcp_servers,
)
from ..capabilities.stacks import NativePrompt
from ..capabilities.tools.spawn_agent import SpawnAgentTool
from ..config import setting
from ..core.cancellation import CancellationToken
from ..core.event_type import (
    ConnectionErrorEvent,
    CoreEvent,
    FatalErrorEvent,
    ModelStreamChunkEvent,
    ReasoningCompleteEvent,
)
from ..core.harness import messages as harness
from ..core.harness.hook import HarnessLoopHook, HarnessToolHook
from ..core.harness.permission import AgentPolicy, Judge, Permissions
from ..core.harness.rules import Harness
from ..core.inputs.image import ImagePart
from ..core.inputs.message import InputMessage, UserInput
from ..core.messages import HARNESS_SOURCE, HARNESS_TAG, UserMessage
from ..core.middleware.chain import MiddlewareChain
from ..core.model.agent import AgentSpec
from ..core.model.json_schema import model_from_schema, schema_of
from ..core.tool import ToolDispatcher, ToolRegistry
from ..errors.middleware import StopRun
from ..types.connection import ConnectionProblem
from ..types.run_context import RunContext

AnyClient = CoreLLMClient[t.Any]
ServerConfig = StdioMCPServerConfig | HTTPServerConfig


logger = logging.getLogger(__name__)

class Agent(ComponentBase[AgentSpec]):
    """A model with its tools, skills, memory and sandbox, run by a loop.

    Every piece is given already built and must come from its Core class.
    ``serialize()`` turns the agent into data and ``Agent.deserialize()``
    builds it again.
    """

    component_type = "agent"
    component_schema = AgentSpec
    component_provider_override = "max_ai.agents.Agent"

    NOT_STORABLE: t.ClassVar[str] = "Cannot serialize {what} {name!r}: {hint}"
    TOOL_HINT: t.ClassVar[str] = (
        "tools written as Python functions are code and cannot be stored; "
        "expose them through an MCP server (mcp=[...]) instead."
    )
    COMPONENT_HINT: t.ClassVar[str] = "give it a component_schema, _to_config and _from_config."
    CLOSED: t.ClassVar[str] = "The agent is closed"
    SANDBOX_LOCK: t.ClassVar[str] = "\0sandbox"  # never a session id: those are validated
    # What each piece must be; True when the agent may go without it.
    PIECES: t.ClassVar[tuple[tuple[str, type, bool], ...]] = (
        ("client", CoreLLMClient, False),
        ("memory", CoreMemory, True),
        ("skills", SkillsCore, True),
        ("sandbox", SandboxCore, True),
    )
    # What every element of each list must be.
    LISTS: t.ClassVar[tuple[tuple[str, type], ...]] = (
        ("toolset", CoreTool),
        ("mcp", MCPServerConfig),
        ("a2a", A2AAgentConfig),
        ("knowledge", CoreKnowledge),
        ("prompt_layers", CoreLayer),
        ("middlewares", CoreMiddleware),
    )

    def __init__(
        self,
        name: str,
        description: str,
        instructions: str,
        client: AnyClient,
        *,
        toolset: Sequence[CoreTool] | None = None,
        mcp: Sequence[ServerConfig] | None = None,
        a2a: Sequence[A2AAgentConfig] | None = None,
        memory: CoreMemory | None = None,
        knowledge: Sequence[CoreKnowledge] | None = None,
        skills: SkillsCore | None = None,
        middlewares: Sequence[CoreMiddleware] | None = None,
        output_format: type[BaseModel] | None = None,
        prompt_layers: Sequence[CoreLayer] | None = None,
        sandbox: SandboxCore | None = None,
        policy: AgentPolicy | None = None,
    ) -> None:
        # 1. Keep what was given.
        self.name = name
        self.description = description
        self.instructions = instructions
        self.client = client
        self.toolset = list(toolset or ())
        self.mcp = list(mcp or ())
        self.a2a = list(a2a or ())
        self.memory = memory
        self.knowledge = list(knowledge or ())
        self.skills = skills
        self.middlewares = list(middlewares or ())
        self.output_format = output_format
        self.prompt_layers = list(prompt_layers or ())
        self.sandbox = sandbox
        self.policy = policy or AgentPolicy()  # what the tool calls are checked with; never stored with the agent

        self._validate()
        self._build()

    # -------- CHECKS WHEN IT IS BUILT ----------------------------------------

    def _validate(self) -> None:
        """Every piece must come from its Core class and keep the harness's
        rules; the error names what is wrong. Nothing is built here."""
        # 1. The three texts.
        for what in ("name", "description", "instructions"):
            if not isinstance(getattr(self, what), str):
                raise TypeError(f"{what} must be text")
        if not self.name.strip():
            raise ValueError("name cannot be empty")

        # 2. The answer's format is a class, not an object.
        form = t.cast("object", self.output_format)
        if form is not None and not (isinstance(form, type) and issubclass(form, BaseModel)):
            raise TypeError("output_format must be a pydantic BaseModel class")

        # 3. The pieces that are one object.
        for what, kind, optional in self.PIECES:
            value = getattr(self, what)
            if value is not None or not optional:
                self._check(value, kind, what)

        # 4. The pieces that are a list: each element is checked.
        for what, kind in self.LISTS:
            for value in getattr(self, what):
                self._check(value, kind, what)

        # 5. The harness's rules for what the developer wrote.
        Harness.description_rules(self.description)
        Harness.instruction_rules(self.instructions)
        Harness.custom_prompt_rules(self.prompt_layers)
        Harness.tool_rules(self.toolset)

        # 6. The model's limits and the sandbox's time are the harness's.
        Harness.model_rules(self.client.config)
        if self.sandbox is not None:
            Harness.sandbox_rules()

        # 7. What needs a sandbox has one, and skills have bash.
        Harness.combination_rules(self.toolset, self.sandbox, self.skills, self.memory)

    @staticmethod
    def _check(value: object, kind: type, what: str) -> None:
        """Raise when ``value`` is not a ``kind``, saying what was given."""
        if not isinstance(value, kind):
            given = type(value).__name__
            raise TypeError(f"{what} must be a {kind.__name__}; got {given}")

    # -------- WHAT IT IS MADE OF ---------------------------------------------

    def _build(self) -> None:
        """What the agent is made of once its pieces are known to be right."""
        # 1. What the harness adds: the loop, tracing first, and its own tools.
        self._loop = Harness.loop_rules()
        self.middlewares = Harness.middleware_rules(self.middlewares, self.name)
        self._chain = MiddlewareChain(self.middlewares)
        # Who writes the summaries, when it is another, and who judges the calls.
        others = (getattr(self._loop.compaction, "client", None), Judge.configured())
        for middleware in self.middlewares:
            middleware.check_models([self.client.model, *(one.model for one in others if one is not None)])
        self.tools = Harness.tool_combination(
            self.toolset, self.sandbox, self.skills, self.memory, self.knowledge
        )

        # 2. The MCP servers, connected when a run first needs them.
        self._mcp = MCPClientManager()
        for server in self.mcp:
            self._mcp.add_server(server)
        self._mcp_lock = asyncio.Lock()

        # 3. The remote agents, reached when a run first needs them.
        self._a2a = A2AClientManager()
        self._secrets: dict[str, str] = {}  # see use_secrets
        for remote in self.a2a:
            self._a2a.add_agent(remote)

        self.host_tasks = HostTasks()  # tool calls that go on after their turn
        # 4. What the runs share: one lock per session, one sandbox per user.
        self._locks: weakref.WeakValueDictionary[tuple[str, str], asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._boxes: dict[str, SandboxCore] = {}  # closed when idle, and by close()
        self._dispatchers: dict[tuple[str, str], ToolDispatcher] = {}  # of the turns running now
        self._used: dict[str, float] = {}  # when each user's sandbox was last used
        # user -> session -> until when its task keeps the sandbox on
        self._kept_until: dict[str, dict[str, float]] = {}
        self._subagents: dict[tuple[str, str, str], CancellationToken] = {}  # working now: user, session, call
        self._closed = False

        # 4. close() waits for the runs that are still going.
        self._active = 0
        self._idle = asyncio.Event()
        self._idle.set()

    # -------- WHAT THE APPLICATION CALLS -------------------------------------

    async def run(
        self,
        task: UserInput | None = None,
        ctx: RunContext | None = None,
        *,
        deps: t.Mapping[str, t.Any] | None = None,
        secrets: t.Mapping[str, str | None] | None = None,
        cancellation: CancellationToken | None = None,
    ) -> LoopState:
        """Run one turn to its end. The answer is ``state.message``, why it
        ended ``state.finish_reason``; the conversation stays in ``ctx``.

        ``deps`` are your own objects, for the tools of this turn (``tool_ctx.deps``).
        ``secrets`` are the keys the configs name, as in ``use_secrets``.
        ``cancellation`` stops the turn from outside: it ends with ``cancelled``."""
        state = LoopState()
        async for _ in self.run_stream_events(
            task, ctx, state=state, deps=deps, secrets=secrets, cancellation=cancellation
        ):
            pass
        return state

    async def run_stream(
        self,
        task: UserInput | None = None,
        ctx: RunContext | None = None,
        *,
        state: LoopState | None = None,
        deps: t.Mapping[str, t.Any] | None = None,
        secrets: t.Mapping[str, str | None] | None = None,
        cancellation: CancellationToken | None = None,
    ) -> AsyncGenerator[str]:
        """Run one turn and give out only the text of the answer, as the model writes it."""
        events = self.run_stream_events(
            task, ctx, state=state, stream=True, deps=deps, secrets=secrets, cancellation=cancellation
        )
        async for event in events:
            if isinstance(event, ModelStreamChunkEvent) and event.chunk:
                yield event.chunk

    async def run_stream_events(
        self,
        task: UserInput | None = None,
        ctx: RunContext | None = None,
        *,
        state: LoopState | None = None,
        stream: bool = False,
        deps: t.Mapping[str, t.Any] | None = None,
        secrets: t.Mapping[str, str | None] | None = None,
        cancellation: CancellationToken | None = None,
    ) -> AsyncGenerator[CoreEvent]:
        """Run one turn and give out what happens. ``task`` is what the user
        says now: text, an image, or a list of them; None goes on with ``ctx``
        (an approval was answered). ``state`` is filled with how the turn ended."""
        state, cancellation = state or LoopState(), cancellation or CancellationToken()
        events = self._events(task, ctx, state, stream, deps, secrets, cancellation)
        async for event in self._stoppable(events, state, cancellation):
            yield event

    async def use_secrets(self, secrets: t.Mapping[str, str | None]) -> None:
        """The keys the agent works with from now, all of them: what each MCP
        server, remote agent and skill named in its config. ``run(secrets=...)``
        calls it. They stay in memory until others come, and are never stored."""
        self._secrets = {name: value for name, value in secrets.items() if value}
        self._a2a.use_secrets(self._secrets)
        # A sandbox already open too: its next command reads the new keys.
        if self.skills is not None:
            for box in self._boxes.values():
                box.variables = self.skills.variables(self._secrets)
        async with self._mcp_lock:
            await self._mcp.use_secrets(self._secrets)

    async def say(self, ctx: RunContext, message: UserInput) -> None:
        """Leave what the user says in ``ctx.inbox``, each image made to fit: the
        turn that runs reads it before its next model call. An image is also
        saved in the user's sandbox. What cannot be sent is a ValueError and
        is not kept."""
        # close() waits for an image being saved, as it does for a turn.
        with self._counted():
            await self._hear(ctx, message)

    async def _hear(self, ctx: RunContext, message: UserInput) -> None:
        """``say`` from inside a turn, which is counted already."""
        vision = self.client.config.supports_vision
        ctx.inbox.append(
            await InputMessage.content(message, vision=vision, save=lambda image: self._save_image(ctx, image))
        )

    async def background(self, ctx: RunContext) -> list[BackgroundTask]:
        """How each background task ``ctx`` expects is now: bash's, the MCP
        servers', the remote agents' and the calls that go on here. It only
        looks: the turn is the one that tells the model."""
        found: list[BackgroundTask] = []
        if self._closed:
            return found
        # 1. Bash's, in the user's sandbox: one that is not there was lost.
        box = await self._sandbox(ctx) if ctx.tasks and ctx.session_id else None
        if box is not None and ctx.session_id:
            known = {task.id: task.state for task in await box.tasks(ctx.session_id, lines=0)}
            found += [
                BackgroundTask(BackgroundType.BASH, task_id, known.get(task_id, TaskStatus.LOST), command)
                for task_id, command in ctx.tasks.items()
            ]
        # 2. The MCP servers': the ones that ended, kept for the turn; the rest still run.
        if ctx.mcp_tasks:
            ended = {task.task_id: result for task, result in await self._mcp.collect_tasks(ctx, keep=True)}
            for task_id, kept in ctx.mcp_tasks.items():
                state = TaskStatus.RUNNING
                if task_id in ended:
                    state = TaskStatus.LOST if ended[task_id] is None else TaskStatus.DONE
                found.append(BackgroundTask(BackgroundType.MCP, task_id, state, str(kept["tool_name"])))
        # 3. The remote agents': the same way.
        if ctx.a2a_tasks:
            said = {task.key: answer for task, answer in await self._a2a.collect_tasks(ctx, keep=True)}
            for key, kept in ctx.a2a_tasks.items():
                state = TaskStatus.RUNNING
                if key in said:
                    state = TaskStatus.LOST if said[key] is None else TaskStatus.DONE
                task = A2ATask.model_validate(kept)
                found.append(BackgroundTask(BackgroundType.A2A, key, state, f"{task.tool_name}: {task.name}"))
        # 4. The calls that go on in this program.
        found += [
            BackgroundTask(BackgroundType.HOST, call_id, self.host_tasks.state(ctx, call_id), tool)
            for call_id, tool in ctx.host_tasks.items()
        ]
        return found

    async def stop_background(self, ctx: RunContext, task: BackgroundTask) -> None:
        """Stop one background task of ``ctx`` for the host. It stays expected:
        the next turn tells the model it was stopped."""
        # 1. On an MCP server: the server is asked to cancel it.
        if task.type is BackgroundType.MCP:
            await self._mcp.cancel_task(ctx, task.id)
            return
        # 2. On another agent: it is asked to cancel it.
        if task.type is BackgroundType.A2A:
            await self._a2a.cancel_task(ctx, task.id)
            return
        # 3. In this program: a subagent says what it had done, any other call is cancelled.
        if task.type is BackgroundType.HOST:
            if self.stop_subagent(ctx, task.id):
                return
            await self.host_tasks.stop(ctx, task.id)
            return
        # 4. In the sandbox: the command and all it started.
        box = await self._sandbox(ctx)
        if box is not None and ctx.session_id:
            await box.stop_task(ctx.session_id, task.id)

    async def tell_background(
        self, ctx: RunContext, *, state: LoopState | None = None, stream: bool = False,
        deps: t.Mapping[str, t.Any] | None = None,
        secrets: t.Mapping[str, str | None] | None = None,
        cancellation: CancellationToken | None = None,
    ) -> AsyncGenerator[CoreEvent]:
        """The turn that tells the model the background tasks that ended; no
        turn when another one told them meanwhile."""
        state, cancellation = state or LoopState(), cancellation or CancellationToken()
        events = self._events(
            None, ctx, state, stream, deps, secrets, cancellation, only_if=lambda: self._ended(ctx)
        )
        async for event in self._stoppable(events, state, cancellation):
            yield event

    async def _ended(self, ctx: RunContext) -> bool:
        return any(task.state is not TaskStatus.RUNNING for task in await self.background(ctx))

    async def _stoppable(
        self, events: AsyncGenerator[CoreEvent], state: LoopState, cancellation: CancellationToken
    ) -> AsyncGenerator[CoreEvent]:
        """``events`` until ``cancellation`` stops them: then the turn ends, without
        an error. Only the turn is cancelled, never the code that reads its events."""
        # 1. Stopped before it began: nothing runs.
        stopped = cancellation.is_cancelled()
        while not stopped:
            try:
                with cancellation.stopping():
                    event = await anext(events, None)
            except asyncio.CancelledError:
                # 2. Stopped from outside, without the token: the tools learn it from the
                #    token all the same, and who cancelled the task gets their cancel.
                task = asyncio.current_task()
                stopped = cancellation.is_cancelled() and not (task and task.cancelling())
                cancellation.cancel()
                if not stopped:
                    raise
                continue
            if event is None:
                return
            yield event
        # 3. How it ended, as in any other turn.
        state.finish_reason = "cancelled"
        yield ReasoningCompleteEvent(
            source=self.name, finish_reason=state.finish_reason, total_iterations=state.iteration
        )

    @staticmethod
    def interrupt(ctx: RunContext) -> None:
        """The user stopped: every open call gets its answer and the model is told."""
        ToolDispatcher.close_interrupted(ctx)
        ctx.messages.append(
            UserMessage(source=HARNESS_SOURCE, content=f"{HARNESS_TAG} {harness.TURN_INTERRUPTED}")
        )

    async def _events(
        self,
        task: UserInput | None,
        ctx: RunContext | None,
        state: LoopState,
        stream: bool,
        deps: t.Mapping[str, t.Any] | None,
        secrets: t.Mapping[str, str | None] | None,
        cancellation: CancellationToken,
        only_if: t.Callable[[], t.Awaitable[bool]] | None = None,
    ) -> AsyncGenerator[CoreEvent]:
        """One turn, counted while it runs so ``close()`` can wait for it."""
        with self._counted():
            if secrets is not None:
                await self.use_secrets(secrets)
            async for item in self._turn(task, ctx, state, stream, deps, cancellation, only_if):
                yield item

    @contextmanager
    def _counted(self) -> Generator[None]:
        """Work that ``close()`` waits for; none begins once it was called."""
        if self._closed:
            raise RuntimeError(self.CLOSED)
        self._active += 1
        self._idle.clear()
        try:
            yield
        finally:
            self._active -= 1
            if self._active == 0:
                self._idle.set()

    async def approve(self, ctx: RunContext, call_id: str, *, always: bool = False) -> bool:
        """Approve a call that waits for the user; call ``run(None, ctx)``
        after. ``always`` keeps a rule in what the user chose so it is not
        asked again; code the model writes is approved this once only. Whether
        a rule was kept."""
        # 1. Approve this call.
        record = ctx.tool_state.records[call_id]
        record.approve()
        # 2. Keep the rule, unless this call may only be approved once.
        rules = Permissions(self.policy.policy)
        if not always or not rules.can_be_kept(record.tool_name, record.parameters):
            return False
        # 3. In what the user chose: the host saves it (``policy.permission.to_yaml()``).
        for rule in rules.rules_for(record.tool_name, record.parameters):
            self.policy.permission.add("allow", rule)
        return True

    async def close(self) -> None:
        """Refuse new runs, wait for the ones still going, then release the
        MCP connections, the sandbox and the client."""
        first = not self._closed
        self._closed = True
        await self._idle.wait()
        if not first:
            return
        # The calls that go on by themselves, before what they use is closed.
        await self.host_tasks.close()
        await self._mcp.disconnect_all()
        await self._a2a.disconnect_all()
        # The users' sandboxes, not self.sandbox: that one has no user.
        for box in self._boxes.values():
            # Its background tasks first: one that cannot be stopped is only told.
            try:
                await box.stop_tasks()
            except Exception:  # noqa: BLE001 — never keeps the sandbox from closing
                logger.warning("The background tasks could not be stopped", exc_info=True)
            await box.close()
        self._boxes.clear()
        self._used.clear()
        self._kept_until.clear()
        await self.client.aclose()

    # -------- ONE TURN, STEP BY STEP -----------------------------------------

    async def _turn(
        self,
        task: UserInput | None,
        ctx: RunContext | None,
        state: LoopState,
        stream: bool,
        deps: t.Mapping[str, t.Any] | None,
        cancellation: CancellationToken,
        only_if: t.Callable[[], t.Awaitable[bool]] | None = None,
    ) -> AsyncGenerator[CoreEvent]:
        """One turn over ``ctx``: each step below is one small method.
        ``only_if`` is asked once the session is this turn's: False, no turn."""
        ctx = ctx if ctx is not None else RunContext()
        ctx.session_id = ctx.session_id or ctx.run_id
        # 1. Messages of one session wait for each other; other sessions overlap.
        async with self._lock(ctx):
            if only_if is not None and not await only_if():
                return
            # 2. What the user says enters as steering: the loop puts it in the
            #    conversation and closes a question left without answer.
            said = None
            if task is not None:
                await self._hear(ctx, task)
                said = ctx.inbox[-1]
            # 3. The turn, with the middlewares around all of it.
            try:
                async for event in self._chain.turn(
                    ctx, lambda: self._steps(ctx, state, stream, deps, cancellation)
                ):
                    yield event
            except asyncio.CancelledError:
                # Stopped with the token: the conversation is left ready to go on.
                if cancellation.is_cancelled():
                    self.interrupt(ctx)
                raise
            except StopRun as error:
                # A middleware ended it: nothing is kept for the next turn.
                ctx.inbox.clear()
                ToolDispatcher.close_interrupted(ctx, f"Interrupted by the system: {error.label}.")
                yield self._loop.end(
                    ctx, state, Stop(reason=error.finish_reason, answer=error.message)
                )
            except Exception:
                # It failed before the loop took what the user said: a new try sends it again.
                if said is not None and ctx.inbox and ctx.inbox[-1] == said:
                    ctx.inbox.pop()
                raise
            finally:
                # 4. Only a turn that used the sandbox looks at it again: the session's
                #    files, and its idle time counted from now.
                dispatcher = self._dispatchers.pop((ctx.user_id, ctx.session_id or ctx.run_id), None)
                box = dispatcher.sandbox if dispatcher is not None else None
                if box is not None:
                    await self._worked(box, ctx)

    async def _steps(
        self, ctx: RunContext, state: LoopState, stream: bool, deps: t.Mapping[str, t.Any] | None,
        cancellation: CancellationToken, parent: RunContext | None = None,
    ) -> AsyncGenerator[CoreEvent]:
        """What a turn does: get ready, then the loop. A failure while
        getting ready ends like one in the loop: an event, then the error.
        ``parent``: the conversation that started this subagent's turn (see ``_spawn``)."""
        child = parent is not None
        try:
            # 1. Sandboxes idle too long are closed. This turn opens its own now only to
            #    look in it: the first photo of the skills, or the session's background tasks.
            await self._release_idle()
            if self.skills is None:
                ctx.skills = {}
            box = await self._sandbox(ctx, sync=True) if ctx.skills is None or ctx.tasks else None
            # 2. Which tools there are and who watches them; the first tool that
            #    needs the sandbox opens it. The dispatcher is the turn's from now.
            registry = await self._registry(child)
            # The model that writes the summaries also keeps the memory at compaction.
            keeper = getattr(self._loop.compaction, "client", None)
            # A subagent keeps no memory: its task is not the user's words.
            loop_hook = HarnessLoopHook(
                memory=None if child else self.memory, sandbox=box, mcp=self._mcp, a2a=self._a2a, keeper=keeper,
                host=self.host_tasks,
                policy=self.policy.policy,
            )
            dispatcher = await self._dispatcher(registry, box, ctx, loop_hook, deps, cancellation, parent)
            # Esc and the turn's end look at the parent's dispatcher, never a subagent's;
            # and only it starts subagents, from here, where the turn's own count is at hand.
            if not child:
                dispatcher.spawn = lambda call, task, tell: self._spawn(call, task, tell, ctx, state, deps)
                self._dispatchers[(ctx.user_id, ctx.session_id or ctx.run_id)] = dispatcher
            # 3. The prompt, with the memory as it is now.
            if ctx.memory_index is None:
                await loop_hook.refresh_memory(ctx)
            prompt = await self._prompt(ctx, registry)
            # 4. The harness's limits, and the window known before the model.
            counter = self._loop.compaction.counter
            Harness.tools_total_rules(registry.tokens(counter))
            Harness.prompt_rules(counter.count_text(prompt), self.client.config.max_context_window)
            self._loop.measure(ctx, prompt, self.client, dispatcher)
            # 5. What is not connected is told; the turn goes on without it.
            told: set[tuple[str, str]] = set()
            for event in self._not_connected(told):
                yield event
        except Exception as error:
            state.finish_reason = "error"
            yield FatalErrorEvent(
                source=self.name, error_message=str(error), error_type=type(error).__name__
            )
            raise
        # 6. The loop; while it goes, its dispatcher can be told from outside.
        events = self._loop.run(
            ctx, prompt, self.client, dispatcher, stream=stream, hook=loop_hook,
            state=state, output_format=None if child else self.output_format,
            retry=Harness.retry_rules(self.client.retry),
        )
        try:
            async for event in events:
                yield event
        except Exception:
            # 7. What stopped working meanwhile is told also when the turn failed.
            for event in self._not_connected(told):
                yield event
            raise
        for event in self._not_connected(told):
            yield event

    def _not_connected(self, told: set[tuple[str, str]]) -> list[ConnectionErrorEvent]:
        """One event for each MCP server and remote agent that is not connected,
        and each key the skills miss, that is not in ``told`` yet."""
        secret = self.skills.secret if self.skills is not None else None
        events = [
            ConnectionErrorEvent(source=self.name, kind="mcp", name=name, problem=problem)
            for name, problem in self._mcp.problems.items()
        ] + [
            ConnectionErrorEvent(source=self.name, kind="a2a", name=name, problem=problem)
            for name, problem in self._a2a.problems.items()
        ] + [
            ConnectionErrorEvent(source=self.name, kind="skill", name=name, problem=ConnectionProblem.MISSING_KEY)
            for name in (secret.missing(self._secrets) if secret is not None else ())
        ]
        new = [event for event in events if (event.kind, event.name) not in told]
        told.update((event.kind, event.name) for event in new)
        return new

    def send_to_background(self, ctx: RunContext, *, commands: bool = True) -> None:
        """Stop waiting for the command, MCP call or subagents the turn of ``ctx`` is
        running: they go on as background tasks and the turn continues. Nothing
        happens when there is none. ``commands`` False leaves bash's as they are."""
        dispatcher = self._dispatchers.get((ctx.user_id, ctx.session_id or ctx.run_id))
        if dispatcher is not None:
            dispatcher.send_to_background(commands=commands)

    def _lock(self, ctx: RunContext, what: str = "") -> asyncio.Lock:
        """The lock of this user's session, or of ``what`` for the user
        (their sandbox); made the first time it is asked for."""
        key = (ctx.user_id, what or ctx.session_id or ctx.run_id)
        lock = self._locks.get(key)
        if lock is None:
            lock = self._locks[key] = asyncio.Lock()
        return lock

    async def _sandbox(self, ctx: RunContext, *, sync: bool = False) -> SandboxCore | None:
        """The user's sandbox, ready; None without one. Made ready once per
        user: later turns get the same one. ``sync``: a turn opens it, so the
        skills are synced and ``ctx.skills`` is taken again."""
        if self.sandbox is None:
            return None
        await self._release_idle()
        async with self._lock(ctx, self.SANDBOX_LOCK):
            # 1. Made ready the first time, and again after it was idle.
            box = self._boxes.get(ctx.user_id)
            if box is None:
                box = self.sandbox.bind(ctx.user_id)
                await box.prepare()
            # The keys of the skills as they are now: each command reads them when it starts.
            if self.skills is not None:
                box.variables = self.skills.variables(self._secrets)
            # 2. Under the lock: two turns of the user never install at once.
            if sync:
                await self._sync_skills(box, ctx)
            # 3. Kept only once it is ready: a failure tries again next turn.
            self._boxes[ctx.user_id] = box
            self._used[ctx.user_id] = time.monotonic()
        return box

    async def _sync_skills(self, box: SandboxCore, ctx: RunContext) -> None:
        """Install the skills that are missing or changed, then take ``ctx.skills``
        again. A source that fails, fails the turn that has no photo yet; with
        one, it is only logged and the photo stays."""
        # 1. An agent without skills has nothing to install: its photo is empty already.
        if self.skills is None:
            return
        # 2. Install what changed.
        try:
            await self.skills.sync(box)
        except Exception:
            if ctx.skills is None:
                raise
            logger.warning("The skills of %s could not be synced", ctx.user_id, exc_info=True)
            return
        # 3. The photo: the skills this agent was given, as they are installed.
        installed = await box.installed_skills()
        ctx.skills = {
            name: {"key": installed[name]["key"], "description": installed[name]["description"]}
            for name in self.skills.skills
            if name in installed
        }

    async def _open(
        self, ctx: RunContext, loop_hook: HarnessLoopHook, parent: RunContext | None = None,
    ) -> SandboxCore:
        """The user's sandbox for the first tool of the turn that needs it; the
        loop's hook gets it too, for the background tasks that tool may start."""
        # 1. A subagent opens it through the turn that started it: that turn's
        #    end then looks at the files and the tasks, as for a tool of its own.
        key = (parent.user_id, parent.session_id or parent.run_id) if parent is not None else None
        mine = self._dispatchers.get(key) if key is not None else None
        if mine is not None and mine.open_sandbox is not None:
            if mine.sandbox is None:
                mine.sandbox = await mine.open_sandbox()
            box = mine.sandbox
        else:
            # 2. The turn's own first tool.
            box = t.cast("SandboxCore", await self._sandbox(ctx, sync=True))  # asked only when the agent has one
        loop_hook.sandbox = box
        return box

    async def _save_image(self, ctx: RunContext, image: ImagePart) -> str | None:
        """Save an image of the user in the session's workspace, as it came, and
        return where it is; None without a sandbox or when it fails: the model
        still sees the image."""
        try:
            # 1. The user's sandbox: it is opened now when it was not.
            box = await self._sandbox(ctx)
            if box is None:
                return None
            # 2. A name of its own: two images never take each other's place.
            name = f"images/{uuid.uuid4().hex[:8]}{image.extension}"
            return await box.upload_file(ctx.session_id or ctx.run_id, name, image.data)
        except Exception:  # noqa: BLE001 — a file not saved never stops what the user said
            logger.warning("An image of session %s could not be saved", ctx.session_id, exc_info=True)
            return None

    async def _worked(self, box: SandboxCore, ctx: RunContext) -> None:
        """A turn, or a subagent in the background, ended its work in the sandbox:
        the session's files as they are now, and its idle time counted from now."""
        await self._take_files(box, ctx)
        self._used[ctx.user_id] = time.monotonic()
        await self._keep(box, ctx)

    async def _take_files(self, box: SandboxCore, ctx: RunContext) -> None:
        """Look again at the files of the session's workspace. When they
        cannot be listed the last list stays: the turn ended well."""
        try:
            ctx.workspace_files = await box.workspace_files(ctx.session_id or ctx.run_id)
        except Exception:  # noqa: BLE001 — never breaks a turn that ended
            logger.warning("The files of session %s could not be listed", ctx.session_id, exc_info=True)

    async def _release_idle(self) -> None:
        """Close the sandbox of each user with no turn going and none for
        ``harness_sandbox_seconds``: what it held is released (a network),
        and the user gets one again, with the same files, when they come back."""
        limit = time.monotonic() - setting.harness_sandbox_seconds
        for user in [user for user, used in self._used.items() if used <= limit]:
            # 1. Under the user's sandbox lock: a turn of theirs that starts
            #    now waits, and then makes a new one.
            async with self._lock(RunContext(user_id=user), self.SANDBOX_LOCK):
                if self._used.get(user, limit + 1) > limit or self._turns(user):
                    continue
                box = self._boxes.pop(user, None)
                del self._used[user]
                self._kept_until.pop(user, None)
                # 2. One that cannot be closed is only told: the turn goes on.
                try:
                    if box is not None:
                        await box.close()
                except Exception:  # noqa: BLE001 — never stops another user's turn
                    logger.warning("The idle sandbox of %s could not be closed", user, exc_info=True)

    def _turns(self, user: str) -> int:
        """How much of ``user`` is at work: the turns, each holding the lock of its
        session, and the subagents, which may go on after theirs."""
        turns = sum(
            lock.locked()
            for (owner, what), lock in list(self._locks.items())
            if owner == user and what != self.SANDBOX_LOCK
        )
        return turns + self._working(user)

    def _working(self, user: str) -> int:
        """How many subagents of ``user`` work now, in the background too."""
        return sum(owner == user for owner, _, _ in self._subagents)

    async def _keep(self, box: SandboxCore, ctx: RunContext) -> None:
        """Tell the sandbox how long to stay on after this turn, only when the
        session has or had background tasks: the task time while one runs, the
        idle time once its last one ended and no other session has one."""
        sessions = self._kept_until.setdefault(ctx.user_id, {})
        session, now = ctx.session_id or ctx.run_id, time.monotonic()
        # 1. No session of the user has or had tasks: the time is not this turn's to set.
        if not ctx.tasks and not sessions:
            return
        # 2. It left tasks: on for the task time and one more look of the watcher.
        had = sessions.pop(session, None) is not None
        if ctx.tasks:
            margin = setting.harness_task_watch_max_seconds
            sessions[session] = now + setting.harness_task_seconds + margin
        left = max(sessions.values(), default=0) - now
        # 3. Its tasks ended while another turn is at work: a mark already past
        #    is left, so that turn gives the time back at its own end.
        if not ctx.tasks and self._turns(ctx.user_id) > 1:
            if had:
                sessions[session] = now
            return
        # 4. Its tasks ended while another session still has one: that one's time stays.
        if not ctx.tasks and left > 0:
            return
        # 5. Back to idle: the marks that passed are forgotten.
        if left <= 0:
            sessions.clear()
        # 6. A sandbox that cannot be told stays on its own time: the turn ended well.
        try:
            await box.keep(max(setting.harness_sandbox_idle_seconds, left))
        except Exception:  # noqa: BLE001 — never breaks a turn that ended
            logger.warning("The sandbox of %s could not be told how long to stay on", ctx.user_id, exc_info=True)

    async def _registry(self, child: bool = False) -> ToolRegistry:
        """The tools of a run: the agent's, the MCP servers' and what reaches them.
        A subagent (``child``) gets no tool that starts subagents or that always
        waits for a person."""
        tools = [
            tool for tool in self.tools
            if not (child and (isinstance(tool, SpawnAgentTool) or tool.waits_for_user))
        ]

        # 1. MCP servers connect once; one that is down is skipped.
        if self.mcp:
            async with self._mcp_lock:
                await self._mcp.connect_all()
            tools += self._mcp.get_tools()
        # The remote agents: one tool each; one that cannot be reached is skipped.
        if self.a2a:
            tools += await self._a2a.get_tools()

        # 2. A tool with a name already taken is left out: the first one wins.
        registry = ToolRegistry()
        for tool in tools:
            if registry.get(tool.name) is None:
                registry.register(tool)

        # 3. Few deferred tools go loaded; many are found and called through two tools.
        Harness.deferred_rules(registry)
        return registry

    async def _dispatcher(
        self, registry: ToolRegistry, box: SandboxCore | None, ctx: RunContext,
        loop_hook: HarnessLoopHook, deps: t.Mapping[str, t.Any] | None = None,
        cancellation: CancellationToken | None = None, parent: RunContext | None = None,
    ) -> ToolDispatcher:
        """Who runs the tools of a run, watched by the harness's hook with the user's rules.
        ``box`` is the sandbox when the turn opened it already; else a tool opens it.
        With ``parent`` it is a subagent's: it has nobody to ask."""
        child = parent is not None
        # Only the skills this agent was given count, whatever is in the folder.
        loaded = self.skills.skills if self.skills is not None else []
        # A script of theirs is trusted only where the model cannot write it:
        # a sandbox that isolates (Docker, E2B). Both facts need no open sandbox.
        sandbox = self.sandbox
        isolated = sandbox is not None and sandbox.isolated
        skills = [str(sandbox.layout.skills / name) for name in loaded] if sandbox is not None and isolated else []
        hook = HarnessToolHook(
            agent=self.name, policy=self.policy, skills=skills,
            context_window=self.client.config.max_context_window,
            # A subagent's task was written by the model: the judge reads what the user asked.
            request=HarnessToolHook.last_request(parent) if parent is not None else None,
        )
        return ToolDispatcher(
            registry, box, deps=dict(deps or {}), hook=hook, middleware=self._chain, skills=loaded,
            timeout=setting.tool_timeout_seconds, max_parallel=setting.harness_parallel_tools,
            open_sandbox=(lambda: self._open(ctx, loop_hook, parent)) if sandbox is not None else None,
            cancellation=cancellation,
            alone=child,
            # A subagent's conversation ends with it: nobody would read a late answer.
            host=None if child else self.host_tasks,
        )

    async def _spawn(
        self, call_id: str, task: str, tell: t.Callable[[CoreEvent], None], parent: RunContext,
        turn: LoopState, deps: t.Mapping[str, t.Any] | None,
    ) -> tuple[str, str]:
        """A subagent for one task: this same agent with an empty conversation.
        How it ended and its last text; what happens meanwhile goes to ``tell``,
        and what it spends is added to ``turn``, the parent's, or to the one that
        tells its end when the parent's did not wait. ``call_id`` is the
        ``spawn_agent`` call it answers: ``stop_subagent`` names it."""
        # 1. The user's place for it, those in the background counted too.
        if self._working(parent.user_id) >= setting.harness_parallel_subagents:
            return SpawnAgentTool.FULL, ""
        # 2. Its own token: stopping it leaves the turn going.
        own = CancellationToken()
        key = (parent.user_id, parent.session_id or parent.run_id, call_id)
        self._subagents[key] = own
        # 3. Its own conversation in the parent's session: same workspace, folder and skills.
        ctx = RunContext(
            user_id=parent.user_id, session_id=parent.session_id, cwd=parent.cwd,
            skills=parent.skills, memory_index=parent.memory_index,
        )
        state = LoopState()
        try:
            await self._hear(ctx, task)
            # 4. A turn's steps without its lock: the parent's turn holds it, or did not wait.
            with own.stopping():
                async for event in self._steps(ctx, state, False, deps, own, parent=parent):
                    tell(event)
        except asyncio.CancelledError:
            # 5. The turn was stopped, not this subagent alone: its tools hear it
            #    and the stop goes on up.
            if not own.is_cancelled():
                own.cancel()
                raise
        finally:
            try:
                # 6. What it left in the background is the parent's to watch, and what
                #    it spent is the turn's, also when it was stopped or failed.
                if not self.host_tasks.leave(parent, call_id, ctx, state.usage):
                    parent.tasks.update(ctx.tasks)
                    parent.mcp_tasks.update(ctx.mcp_tasks)
                    parent.a2a_tasks.update(ctx.a2a_tasks)
                    turn.usage = turn.usage + state.usage
                # 7. Its turn did not wait: both are told with its end, and the end of
                #    the sandbox's work is seen to here.
                elif not self._closed and (box := self._boxes.get(parent.user_id)) is not None:
                    await self._worked(box, parent)
            finally:
                self._subagents.pop(key, None)  # last: until here it is at work
        return (SpawnAgentTool.STOPPED if own.is_cancelled() else state.finish_reason), state.text

    def stop_subagent(self, ctx: RunContext, call_id: str) -> bool:
        """Stop one subagent of ``ctx``, by its ``spawn_agent`` call, waited for or in
        the background. The turn goes on and the model is told. Whether it was working."""
        token = self._subagents.get((ctx.user_id, ctx.session_id or ctx.run_id, call_id))
        if token is None:
            return False
        token.cancel()
        return True

    async def _prompt(self, ctx: RunContext, registry: ToolRegistry) -> str:
        """The system prompt: who the agent is and the pieces it has. Which
        layer goes with each piece is the prompt stack's to know."""
        variables = {
            "name": self.name, "description": self.description,
            "instructions": self.instructions,
            "current_date": datetime.now(UTC).date().isoformat(),
            "max_output_tokens": self.client.config.max_output_tokens,
        }
        return await NativePrompt.build(
            registry, variables,
            session=ctx.session_id or ctx.run_id,
            sandbox=self.sandbox, skills=ctx.skills, memory=self.memory,
            memory_index=ctx.memory_index or "",
            knowledge=bool(self.knowledge),
            remote_agents=[tool.name for tool in registry.all_tools() if isinstance(tool, A2ATool)],
            extra=self.prompt_layers,
        )

    # -------- STORED AND BUILT AGAIN -----------------------------------------

    def _to_config(self) -> AgentSpec:
        dump = self._dump
        form = self.output_format
        return AgentSpec(
            name=self.name,
            description=self.description,
            instructions=self.instructions,
            client=dump(self.client, "client"),
            toolset=[dump(tool, "tool") for tool in self.toolset],
            mcp=json.loads(serialize_mcp_servers(self.mcp)),
            a2a=list(self.a2a),
            memory=dump(self.memory, "memory") if self.memory is not None else None,
            knowledge=[dump(source, "knowledge") for source in self.knowledge],
            skills=dump(self.skills, "skills") if self.skills is not None else None,
            middlewares=[dump(item, "middleware") for item in self.middlewares],
            output_format=schema_of(form) if form is not None else None,
            prompt_layers=[dump(layer, "prompt layer") for layer in self.prompt_layers],
            sandbox=dump(self.sandbox, "sandbox") if self.sandbox is not None else None,
        )

    @classmethod
    def _from_config(cls, config: AgentSpec) -> t.Self:
        load = cls._load
        form = config.output_format
        # What comes back is checked again by the constructor.
        return cls(
            name=config.name,
            description=config.description,
            instructions=config.instructions,
            client=load(config.client),
            toolset=[load(tool) for tool in config.toolset],
            mcp=list(config.mcp),
            a2a=list(config.a2a),
            memory=load(config.memory),
            knowledge=[load(source) for source in config.knowledge],
            skills=load(config.skills),
            middlewares=[load(item) for item in config.middlewares],
            output_format=model_from_schema(form) if form is not None else None,
            prompt_layers=[load(layer) for layer in config.prompt_layers],
            sandbox=load(config.sandbox),
        )

    @staticmethod
    def _dump(component: ComponentBase[t.Any], what: str) -> dict[str, t.Any]:
        """A component as storable data; a clear error when it cannot be stored."""
        try:
            return component.serialize().model_dump(exclude_none=True)
        except (NotImplementedError, AttributeError, TypeError) as error:
            name = getattr(component, "name", None) or type(component).__name__
            hint = Agent.TOOL_HINT if what == "tool" else Agent.COMPONENT_HINT
            raise TypeError(Agent.NOT_STORABLE.format(what=what, name=name, hint=hint)) from error

    @staticmethod
    def _load(data: dict[str, t.Any] | None) -> t.Any:
        """The component stored in ``data``; None when nothing was stored."""
        return ComponentBase[t.Any].deserialize(data) if data is not None else None
