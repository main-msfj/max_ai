"""Layer that says which other agents can be talked to, and how."""

import typing as t
from pathlib import Path

from ...base.component import Component
from ...base.layer import CoreLayer
from ...core.model.stacks import StackConfig


class RemoteAgentsLayer(Component[StackConfig], CoreLayer):
    """
    Prompt layer for the remote agents (A2A): names their tools and gives
    the rules of talking to them. What each agent does is in its tool's
    description. Renders nothing when there is none.

    Template Variables:
        remote_agents (required): the names of the tools, one per agent.
    """

    component_schema = StackConfig
    component_type = "prompts"
    component_provider_override = "max_ai.capabilities.stacks.RemoteAgentsLayer"

    def __init__(
        self,
        template: str | None = None,
        load_from: str | Path | None = None,
        extra_variables: dict[str, t.Any] | None = None,
    ) -> None:
        super().__init__(
            name="RemoteAgentsLayer",
            template=template,
            load_from=load_from,
            extra_variables=extra_variables,
        )

    def _default_template(self) -> str:
        return self._load_file(self._DEFAULT_TEMPLATE_PATH / f"{self.name}.j2")

    def _required_variables(self) -> set[str]:
        return {"remote_agents"}
