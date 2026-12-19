"""The memory in Azure Blob Storage: ``<container>/<user_id>/<name>.md``, one blob per fact."""

from __future__ import annotations

import os
import re
import typing as t
from urllib.parse import quote, unquote

from pydantic import BaseModel

from ...base.memory import CoreMemory, Fact

if t.TYPE_CHECKING:
    from azure.storage.blob.aio import ContainerClient


class AzureBlobMemoryConfig(BaseModel):
    """What is stored of an ``AzureBlobMemory``: where it is, never a key."""

    account: str
    container: str
    account_key_env: str | None = None  # the variable's name, never the key


class AzureBlobMemory(CoreMemory):
    """One folder per user, one Markdown blob per fact, the same text a
    ``LocalMemory`` file holds. It enters with the account key named by
    ``account_key_env``; without one, with the Azure identity
    (``DefaultAzureCredential``). The container must exist. Needs
    ``pip install 'maxai[azure]'``. Close it with ``await memory.close()``."""

    component_schema = AzureBlobMemoryConfig
    component_provider_override = "max_ai.capabilities.memory.AzureBlobMemory"
    ACCOUNT: t.ClassVar[str] = r"[a-z0-9]{3,24}"  # Azure's rule for an account name
    URL: t.ClassVar[str] = "https://{account}.blob.core.windows.net"
    CONTENT_TYPE: t.ClassVar[str] = "text/markdown; charset=utf-8"

    def __init__(self, account: str, container: str, *, account_key_env: str | None = None) -> None:
        if not re.fullmatch(self.ACCOUNT, account):
            raise ValueError("account is the name of the storage account: 3 to 24 lower case letters and digits")
        self.account = account
        self.container = container
        self.account_key_env = account_key_env
        self._client: ContainerClient | None = None
        self._identity: t.Any = None  # the credential to close, when it enters by identity

    def _to_config(self) -> AzureBlobMemoryConfig:
        return AzureBlobMemoryConfig(
            account=self.account, container=self.container, account_key_env=self.account_key_env,
        )

    @classmethod
    def _from_config(cls, config: AzureBlobMemoryConfig) -> t.Self:  # type: ignore[override]
        return cls(config.account, config.container, account_key_env=config.account_key_env)

    # -------- CONNECTION ------------------------------------------------------------
    def client(self) -> ContainerClient:
        """The container, opened at the first call: with the key when one is named, else with the identity."""
        if self._client is not None:
            return self._client
        from azure.storage.blob.aio import ContainerClient

        url = self.URL.format(account=self.account)
        # 1. By key: read now from the environment, and never kept on this object.
        if self.account_key_env is not None:
            key = os.environ.get(self.account_key_env)
            if not key:
                raise ValueError(f"the variable {self.account_key_env} is not set: it holds the storage account's key")
            credential: t.Any = {"account_name": self.account, "account_key": key}
        # 2. By identity: whoever this process is for Azure.
        else:
            from azure.identity.aio import DefaultAzureCredential

            credential = self._identity = DefaultAzureCredential()
        self._client = ContainerClient(url, self.container, credential=credential)
        return self._client

    async def close(self) -> None:
        client, identity, self._client, self._identity = self._client, self._identity, None, None
        if client is not None:
            await client.close()
        if identity is not None:
            await identity.close()

    # -------- BACKEND HOOKS ---------------------------------------------------------
    async def _list(self, user_id: str) -> list[Fact]:
        # One call for the whole index: type and description travel as the blob's metadata.
        facts: list[Fact] = []
        async for blob in self.client().list_blobs(name_starts_with=f"{user_id}/", include=["metadata"]):
            name = blob.name.removeprefix(f"{user_id}/").removesuffix(".md")
            if not blob.name.endswith(".md") or not re.fullmatch(self.NAME, name):
                continue
            kept: dict[str, str] = blob.metadata or {}
            facts.append(Fact(name=name, type=unquote(kept.get("type", "")), description=unquote(kept.get("description", ""))))
        return facts

    async def _get(self, user_id: str, name: str) -> Fact | None:
        from azure.core.exceptions import ResourceNotFoundError

        try:
            stream = await self.client().download_blob(f"{user_id}/{name}.md", encoding="utf-8")
        except ResourceNotFoundError:
            return None
        return self.parsed(name, await stream.readall())

    async def _put(self, user_id: str, fact: Fact) -> None:
        from azure.storage.blob import ContentSettings

        # Metadata travels as HTTP headers: plain ASCII only, so it is percent-encoded.
        await self.client().upload_blob(
            f"{user_id}/{fact.name}.md", self.text(fact).encode(), overwrite=True,
            metadata={"type": quote(fact.type), "description": quote(fact.description)},
            content_settings=ContentSettings(content_type=self.CONTENT_TYPE),
        )

    async def _remove(self, user_id: str, name: str) -> bool:
        from azure.core.exceptions import ResourceNotFoundError

        # What the removal itself says: two deletes of one fact, only one did it.
        try:
            await self.client().delete_blob(f"{user_id}/{name}.md")
        except ResourceNotFoundError:
            return False
        return True
