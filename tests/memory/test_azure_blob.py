"""The memory in Azure Blob Storage, on a container kept in a dict: no network."""

from __future__ import annotations

import types

import pytest

pytest.importorskip("azure.storage.blob")

from azure.core.exceptions import ResourceNotFoundError  # noqa: E402

from max_ai.base.component import ComponentBase  # noqa: E402
from max_ai.capabilities.memory import AzureBlobMemory, Fact  # noqa: E402


class Container:
    """What ``AzureBlobMemory`` uses of a ``ContainerClient``."""

    def __init__(self) -> None:
        self.blobs: dict[str, tuple[bytes, dict[str, str]]] = {}

    async def list_blobs(self, name_starts_with: str, include: list[str]):
        for name, (_, metadata) in sorted(self.blobs.items()):
            if name.startswith(name_starts_with):
                yield types.SimpleNamespace(name=name, metadata=metadata)

    async def upload_blob(self, name, data, overwrite, metadata, content_settings):
        # Azure refuses a header that is not plain ASCII.
        "".join(metadata.values()).encode("ascii")
        self.blobs[name] = (data, metadata)

    async def download_blob(self, name, encoding):
        if name not in self.blobs:
            raise ResourceNotFoundError("gone")
        text = self.blobs[name][0].decode(encoding)

        async def readall() -> str:
            return text

        return types.SimpleNamespace(readall=readall)

    async def delete_blob(self, name):
        if self.blobs.pop(name, None) is None:
            raise ResourceNotFoundError("gone")


def memory() -> tuple[AzureBlobMemory, Container]:
    store, container = AzureBlobMemory("account1", "memories"), Container()
    store._client = container  # type: ignore[assignment]
    return store, container


FACT = Fact(name="prefers-uv", type="user", description="Usa uv, no pip: ñ 中文", content="Siempre uv.")


async def test_a_fact_is_one_blob_in_the_users_folder_and_reads_back_whole():
    store, container = memory()
    await store.update("ana", FACT)
    assert list(container.blobs) == ["ana/prefers-uv.md"]
    assert container.blobs["ana/prefers-uv.md"][0].decode() == store.text(FACT)
    assert await store.read("ana", "prefers-uv") == FACT


async def test_the_index_comes_from_one_listing_and_only_of_that_user():
    store, container = memory()
    await store.update("ana", FACT)
    await store.update("anabel", FACT.model_copy(update={"name": "other"}))
    container.blobs["ana/notes.txt"] = (b"not a fact", {})
    assert await store.index("ana") == "- prefers-uv (user): Usa uv, no pip: ñ 中文"


async def test_a_fact_that_is_not_there_reads_as_none_and_deletes_as_false():
    store, _ = memory()
    await store.update("ana", FACT)
    assert await store.read("ana", "nothing") is None
    assert await store.delete("ana", "prefers-uv") is True
    assert await store.delete("ana", "prefers-uv") is False


def test_it_is_stored_with_the_name_of_the_key_variable_never_the_key(monkeypatch):
    monkeypatch.setenv("STORAGE_KEY", "c2VjcmV0LXZhbHVl")
    store = AzureBlobMemory("account1", "memories", account_key_env="STORAGE_KEY")
    dumped = store.serialize().model_dump_json()
    assert "STORAGE_KEY" in dumped and "c2VjcmV0LXZhbHVl" not in dumped
    again = ComponentBase.deserialize(store.serialize())
    assert isinstance(again, AzureBlobMemory) and again.account_key_env == "STORAGE_KEY"


def test_a_key_variable_that_is_not_set_says_its_name(monkeypatch):
    monkeypatch.delenv("STORAGE_KEY", raising=False)
    with pytest.raises(ValueError, match="STORAGE_KEY is not set"):
        AzureBlobMemory("account1", "memories", account_key_env="STORAGE_KEY").client()


def test_an_account_that_is_not_a_name_is_refused():
    with pytest.raises(ValueError, match="name of the storage account"):
        AzureBlobMemory("https://account1.blob.core.windows.net", "memories")
