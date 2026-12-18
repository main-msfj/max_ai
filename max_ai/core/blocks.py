import typing as t

from pydantic import BaseModel, Field

# -------- UNIT BLOCKS -----------------------------------------------------------

class KnowledgeBlock(BaseModel):
    """One text of a knowledge source, as it is stored and as a search gives it."""

    id: str
    content: str
    tokens: int = 0
    metadata: dict[str, t.Any] = Field(default_factory=dict)  # where it comes from: file, page...
    vector: list[float] | None = None  # its meaning, for "hybrid"
    model: str | None = None  # the embedding model that made the vector
    cut: bool = False  # a search gave only its start
