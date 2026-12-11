import typing as t

from pydantic import BaseModel, Field

# -------- UNIT BLOCKS -----------------------------------------------------------

class KnowledgeBlock(BaseModel):
    """Single block of external item"""

    content: str = Field(..., description="External Context")
    tokens: int = Field(default=0)
    metadata: dict[str, t.Any] = Field(default_factory=dict)
