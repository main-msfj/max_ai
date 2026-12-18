"""The prompt layer of the knowledge."""
import typing as t
from pathlib import Path

from ...base.component import Component
from ...base.layer import CoreLayer
from ...core.model.stacks import StackConfig


class KnowledgeLayer(Component[StackConfig], CoreLayer):
    """Tells the model when to search its knowledge and how to use what it
    finds. What each source holds is in the tool's own description; what a
    search returns goes in the conversation, never here.

    ``retrieval_tools``: the names of the tools that search. Without them the
    layer renders empty.
    """

    component_schema = StackConfig
    component_type = "prompts"
    component_provider_override = "max_ai.capabilities.stacks.KnowledgeLayer"

    def __init__(
        self,
        template: str | None = None,
        load_from: str | Path | None = None,
        extra_variables: dict[str, t.Any] | None = None,
    ) -> None:
        """
        Args:
            template: Inline Jinja2 template string referencing
                ``retrieval_tools``. If None, the default is used.
            load_from: Path to a template file (.j2). If None, the
                default is used.
            extra_variables: Additional variables to merge into every
                render() call. Useful when overriding the template with
                one that requires custom variables.
        """
        super().__init__(
            name="KnowledgeLayer",
            template=template,
            load_from=load_from,
            extra_variables=extra_variables,
        )

    def _default_template(self) -> str:
        return self._load_file(self._DEFAULT_TEMPLATE_PATH / f"{self.name}.j2")

    def _optional_variables(self) -> set[str]:
        return {"retrieval_tools"}