"""Where the knowledge is kept: one SQLite file, or MongoDB."""

from ._local import LocalKnowledge, LocalKnowledgeConfig

__all__ = ["LocalKnowledge", "LocalKnowledgeConfig"]
