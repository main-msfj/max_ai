"""Talks to remote agents over A2A, on the host: the secrets never leave it.

Needs the A2A SDK (the ``a2a`` extra); it is imported when an agent is first
reached, so a config can be built and stored without it.
"""

from __future__ import annotations

import asyncio
import logging
import time
import typing as t
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx

from ...base.session_store import validate_id
from ...errors.a2a import A2AAgentError, A2AConfigError, A2AError
from ...types.connection import ConnectionProblem
from ...types.run_context import RunContext
from ._model import A2AAgentConfig, A2AAnswer, A2AState, A2ATask
from .tool import A2ATool

if t.TYPE_CHECKING:
    from a2a.client import Client, ClientCallContext
    from a2a.types.a2a_pb2 import AgentCard, AgentInterface, StreamResponse, Task

logger = logging.getLogger(__name__)


@dataclass
class Remote:
    """One remote agent and, once reached, how it is spoken to."""

    config: A2AAgentConfig
    http: httpx.AsyncClient | None = None  # ours: closed with the manager
    client: Client | None = None  # None: not reached yet
    card: AgentCard | None = None  # what the agent says it is
    problem: ConnectionProblem | None = None  # why it could not be used the last time
    opening: asyncio.Lock = field(default_factory=asyncio.Lock)  # one connection, however many calls


class A2AClientManager:
    """The remote agents of one Agent: sends them messages and looks after
    the tasks they keep running. Every failure is an ``A2AError``."""

    BINDINGS: t.ClassVar[tuple[str, ...]] = ("JSONRPC", "HTTP+JSON")  # what this client speaks
    DESCRIPTION_CHARS: t.ClassVar[int] = 1000  # of what a card says about its agent

    def __init__(self) -> None:
        self._remotes: dict[str, Remote] = {}
        self._secrets: t.Mapping[str, str] = {}  # the keys of the run: only in memory, read at each call

    def use_secrets(self, secrets: t.Mapping[str, str]) -> None:
        """The keys to call with from now; what was told of one that changed is forgotten."""
        before, self._secrets = self._secrets, secrets
        for remote in self._remotes.values():
            secret = remote.config.secret
            if secret is not None and secret.found(before) != secret.found(secrets):
                remote.problem = None

    def add_agent(self, config: A2AAgentConfig) -> None:
        if config.agent_id in self._remotes:
            raise A2AConfigError(f"Agent {config.agent_id!r} is already registered.")
        self._remotes[config.agent_id] = Remote(config)

    # -------- CONNECTION --------------------------------------------------------------
    async def connect(self, agent_id: str) -> Remote:
        """The agent, reached: its card read and a client for it. Done once."""
        remote = self._remotes.get(agent_id)
        if remote is None:
            raise A2AConfigError(f"Agent {agent_id!r} is not registered.")
        # Anyone may read its card, so a key that is missing is said now and
        # not at the first message.
        try:
            remote.config.headers(self._secrets)
        except A2AConfigError as error:
            raise self.failed(agent_id, error) from error
        async with remote.opening:
            if remote.client is None:
                await self._open(remote)
        return remote

    async def _open(self, remote: Remote) -> None:
        from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
        from a2a.utils.errors import A2AError as SDKError

        config = remote.config
        http = self.http(config)
        try:
            # 1. The card: what the agent is and where it is spoken to.
            card = await A2ACardResolver(http, config.url).get_agent_card()
            # 2. The card says how the agent is spoken to; the config says where. Of what
            #    this client speaks, only the addresses on the agent's own server are kept.
            spoken = [
                self.copy(place) for place in card.supported_interfaces
                if place.protocol_binding in self.BINDINGS
            ]
            own = [place for place in spoken if config.serves(place.url)]
            # 3. None there: a card written behind a proxy names the inner address.
            #    The first one is moved to the server of the config, and it is said.
            if spoken and not own:
                named = urlsplit(spoken[0].url).hostname
                spoken[0].url = config.at_home(spoken[0].url)
                logger.warning(
                    "A2A agent %s: its card names the server %s; it is called at %s",
                    config.agent_id, named, urlsplit(config.url).hostname,
                )
                own = spoken[:1]
            del card.supported_interfaces[:]
            card.supported_interfaces.extend(own)
            # 4. The client; a message comes back at once, the task is asked about later.
            client = ClientFactory(ClientConfig(
                streaming=False, polling=True, httpx_client=http,
                supported_protocol_bindings=list(self.BINDINGS),
            )).create(card)
        except (SDKError, httpx.HTTPError, ValueError) as error:
            await http.aclose()
            failed = self.failed(config.agent_id, error)
            remote.problem = remote.problem or ConnectionProblem.NOT_REACHED
            raise failed from error
        except BaseException:
            await http.aclose()
            raise
        remote.http, remote.client, remote.card = http, client, card

    async def disconnect_all(self) -> None:
        """Close every connection; the agents stay registered and are reached again when used."""
        for remote in self._remotes.values():
            client, http = remote.client, remote.http
            remote.client, remote.http, remote.card = None, None, None
            if client is not None:
                await client.close()
            if http is not None:
                await http.aclose()

    @property
    def problems(self) -> dict[str, ConnectionProblem]:
        """The agents that could not be used, each with why."""
        return {key: remote.problem for key, remote in self._remotes.items() if remote.problem is not None}

    async def get_tools(self) -> list[A2ATool]:
        """One tool for each agent that can be reached now; the others are
        left out and tried again the next time."""
        # 1. Every agent is reached at once: one that is down does not hold the others.
        remotes = list(self._remotes.values())
        for remote in remotes:
            # A refused key stays told until a call works: reaching the agent does not try the key.
            if remote.problem is not ConnectionProblem.KEY_REFUSED:
                remote.problem = None
        reached = await asyncio.gather(
            *(self.connect(remote.config.agent_id) for remote in remotes), return_exceptions=True,
        )
        tools: list[A2ATool] = []
        for remote, found in zip(remotes, reached, strict=True):
            # 2. An agent that fails is left out; anything else is not ours to hide.
            if isinstance(found, A2AError):
                logger.warning("A2A agent %s is not available: %s", remote.config.agent_id, found)
                continue
            if isinstance(found, BaseException):
                raise found
            tools.append(A2ATool(remote.config, self.describe(t.cast("AgentCard", found.card)), self))
        return tools

    # -------- MESSAGES AND TASKS ------------------------------------------------------
    async def send(
        self, agent_id: str, text: str, context_id: str | None = None, task_id: str | None = None,
        source_id: str | None = None,
    ) -> A2AAnswer:
        """Say ``text`` to the agent, in the conversation ``context_id`` and to
        the task ``task_id`` when it waits for an answer. A task just made
        comes back as WORKING: ``wait`` looks at it for a while. ``source_id``:
        the run that calls, for the agent to put in its trace."""
        from a2a.helpers.proto_helpers import new_text_message
        from a2a.types.a2a_pb2 import Role, SendMessageRequest
        from a2a.utils.errors import A2AError as SDKError

        remote = await self.connect(agent_id)
        request = SendMessageRequest(message=new_text_message(
            text, context_id=context_id, task_id=task_id, role=Role.ROLE_USER,
        ))
        if source_id:
            request.message.metadata[A2AAgentConfig.SOURCE] = source_id
        try:
            async for said in self._client(remote).send_message(request, context=self._context(remote)):
                remote.problem = None
                return self.answer(said)
        except (SDKError, httpx.HTTPError, ValueError) as error:
            raise self.failed(agent_id, error) from error
        raise A2AAgentError(f"Agent {agent_id!r} answered nothing.")

    async def wait(self, agent_id: str, answer: A2AAnswer) -> A2AAnswer:
        """A task just made says nothing yet: look at it for up to
        ``wait_seconds``, so one that ends or asks soon is the answer of the same call."""
        config = (await self.connect(agent_id)).config
        deadline, delay = time.monotonic() + config.wait_seconds, 0.1
        while answer.state is A2AState.WORKING and answer.task_id:
            # 1. A pause, inside the time left.
            left = deadline - time.monotonic()
            if left <= 0:
                break
            await asyncio.sleep(min(delay, left))
            delay = min(delay * 2, 2.0)
            # 2. One look, which may not take longer than what is left either.
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                async with asyncio.timeout(left):
                    answer = await self._look(agent_id, answer.task_id) or answer
            except (A2AError, TimeoutError):
                break  # it cannot be asked now: it is left running and looked at later
        return answer

    async def collect_tasks(
        self, ctx: RunContext, keep: bool = False,
    ) -> list[tuple[A2ATask, A2AAnswer | None]]:
        """Ask the agents about the tasks of ``ctx``; return and forget the ones
        that ended or ask something. None as the answer: the agent no longer
        has it. ``keep``: only look, the tasks stay in ``ctx``."""
        ended: list[tuple[A2ATask, A2AAnswer | None]] = []
        # 1. Every task is looked at, all at once. None is forgotten yet: a look
        #    that is cancelled loses nothing.
        kept = list(ctx.a2a_tasks.values())
        tasks = [A2ATask.model_validate(item) for item in kept]
        looked = await asyncio.gather(
            *(self._look(task.agent_id, task.task_id) for task in tasks), return_exceptions=True,
        )
        for item, answer in zip(kept, looked, strict=True):
            # The agent can't be asked now: try on the next round.
            if isinstance(answer, A2AError):
                continue
            if isinstance(answer, BaseException):
                raise answer
            if answer is not None and answer.state is A2AState.WORKING:
                continue
            # Read again: the user may have stopped it while the agent was asked.
            ended.append((A2ATask.model_validate(item), answer))
        # 2. The ones that ended are forgotten together.
        if not keep:
            for task, _ in ended:
                ctx.a2a_tasks.pop(task.key, None)
        return ended

    async def cancel_task(self, ctx: RunContext, key: str) -> None:
        """Ask the agent to stop the task kept as ``key`` and mark it as stopped
        by the user. It stays in ``ctx``: the turn that collects it tells the
        model. An agent that cannot be asked is an ``A2AError``, and nothing is marked."""
        from a2a.types.a2a_pb2 import CancelTaskRequest
        from a2a.utils.errors import A2AError as SDKError
        from a2a.utils.errors import TaskNotCancelableError, TaskNotFoundError

        kept = ctx.a2a_tasks.get(key)
        if kept is None:
            return
        task = A2ATask.model_validate(kept)
        # 1. The agent is asked; one that already ended it has nothing left to stop.
        remote = await self.connect(task.agent_id)
        try:
            await self._client(remote).cancel_task(
                CancelTaskRequest(id=task.task_id), context=self._context(remote),
            )
        except (TaskNotCancelableError, TaskNotFoundError):
            pass
        except (SDKError, httpx.HTTPError, ValueError) as error:
            raise self.failed(task.agent_id, error) from error
        remote.problem = None
        # 2. The agent heard it: it was the user who stopped it.
        kept["stopped"] = True

    async def _look(self, agent_id: str, task_id: str) -> A2AAnswer | None:
        """How a task stands now; None when the agent no longer has it."""
        from a2a.types.a2a_pb2 import GetTaskRequest
        from a2a.utils.errors import A2AError as SDKError
        from a2a.utils.errors import TaskNotFoundError

        # An agent taken out of the configuration: its tasks cannot be asked about.
        if agent_id not in self._remotes:
            return None
        remote = await self.connect(agent_id)
        try:
            found = await self._client(remote).get_task(GetTaskRequest(id=task_id), context=self._context(remote))
        except TaskNotFoundError:
            remote.problem = None  # it answered: the key works
            return None
        except (SDKError, httpx.HTTPError, ValueError) as error:
            raise self.failed(agent_id, error) from error
        remote.problem = None
        return self.task_answer(found)

    # -------- WHAT THE SDK GIVES, AS OURS ---------------------------------------------
    @staticmethod
    def http(config: A2AAgentConfig) -> httpx.AsyncClient:
        """What carries the requests to one agent. A redirect is never followed,
        and this same machine is reached without the proxies of the environment."""
        local = urlsplit(config.url).hostname in config.LOCAL
        return httpx.AsyncClient(timeout=config.timeout_seconds, follow_redirects=False, trust_env=not local)

    @staticmethod
    def copy(place: AgentInterface) -> AgentInterface:
        """Our own copy of one address of a card, free to change."""
        from a2a.types.a2a_pb2 import AgentInterface

        mine = AgentInterface()
        mine.CopyFrom(place)
        return mine

    @staticmethod
    def _client(remote: Remote) -> Client:
        return t.cast("Client", remote.client)

    def _context(self, remote: Remote) -> ClientCallContext:
        """What goes with one call: the header with the secret, read now."""
        from a2a.client import ClientCallContext

        return ClientCallContext(service_parameters=remote.config.headers(self._secrets) or None)

    def failed(self, agent_id: str, error: Exception) -> A2AAgentError:
        """``error`` as ours; when it is about the connection, it is kept for who shows it."""
        self._remotes[agent_id].problem = ConnectionProblem.of(error)
        return A2AAgentError(f"Agent {agent_id!r} could not be used: {error}")

    @classmethod
    def answer(cls, said: StreamResponse) -> A2AAnswer:
        """What came back from a message: the agent's own words, or a task."""
        from a2a.helpers.proto_helpers import get_message_text

        if said.HasField("message"):
            return A2AAnswer(
                A2AState.DONE, get_message_text(said.message), context_id=said.message.context_id or None,
            )
        if said.HasField("task"):
            return cls.task_answer(said.task)
        raise A2AAgentError("The agent answered with something that is neither a message nor a task.")

    @staticmethod
    def task_answer(task: Task) -> A2AAnswer:
        """How a task stands, with what it says: its result when it is done,
        else what the agent says about it (its question, or why it stopped)."""
        from a2a.helpers.proto_helpers import get_artifact_text, get_message_text
        from a2a.types.a2a_pb2 import TaskState

        # 1. Its state, in ours; one the agent does not name still runs.
        states = {
            TaskState.TASK_STATE_COMPLETED: A2AState.DONE,
            TaskState.TASK_STATE_INPUT_REQUIRED: A2AState.INPUT_REQUIRED,
            TaskState.TASK_STATE_CANCELED: A2AState.CANCELLED,
            TaskState.TASK_STATE_FAILED: A2AState.FAILED,
            TaskState.TASK_STATE_REJECTED: A2AState.FAILED,
            TaskState.TASK_STATE_AUTH_REQUIRED: A2AState.FAILED,
        }
        state = states.get(task.status.state, A2AState.WORKING)
        # 2. Its words: what it produced, and what it says about how it stands.
        produced = "\n".join(text for text in map(get_artifact_text, task.artifacts) if text)
        status = get_message_text(task.status.message) if task.status.HasField("message") else ""
        if task.status.state == TaskState.TASK_STATE_AUTH_REQUIRED:
            status = f"it asks for credentials this client does not give. {status}".strip()
        text = (produced or status) if state is A2AState.DONE else (status or produced)
        # 3. Its run, only for the trace: one that is not an id is left out.
        given = task.metadata.fields.get(A2AAgentConfig.RUN)
        try:
            run_id = validate_id("run_id", given.string_value) if given is not None else None
        except ValueError:
            run_id = None
        return A2AAnswer(state, text, context_id=task.context_id or None, task_id=task.id, run_id=run_id)

    @classmethod
    def describe(cls, card: AgentCard) -> str:
        """What the model reads about the agent: what its card says it is and can do."""
        lines = [card.description.strip() or f"The remote agent {card.name}."]
        lines += [f"- {skill.name}: {skill.description.strip()}" for skill in card.skills]
        return "\n".join(lines)[: cls.DESCRIPTION_CHARS]
