"""Serializable configuration for LocalQuotaStore."""

from __future__ import annotations

from pydantic import BaseModel


class LocalQuotaStoreConfig(BaseModel):
    """Configuration options for ``LocalQuotaStore``."""

    base_path: str
