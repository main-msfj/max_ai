"""Serializable configuration for SQLiteSessionStore."""

from __future__ import annotations

from pydantic import BaseModel


class SQLiteSessionStoreConfig(BaseModel):
    """Configuration options for ``SQLiteSessionStore``."""

    path: str