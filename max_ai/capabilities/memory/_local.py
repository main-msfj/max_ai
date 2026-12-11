"""The memory as files: ``<path>/<user_id>/<name>.md``, one per fact."""

from __future__ import annotations

import asyncio
import os
import re
import typing as t
from pathlib import Path

from pydantic import BaseModel

from ...base.memory import CoreMemory, Fact


class LocalMemoryConfig(BaseModel):
    """What is stored of a ``LocalMemory``: where its folder is."""

    path: str


class LocalMemory(CoreMemory):
    """One folder per user, one Markdown file per fact:
    ``<path>/<user_id>/<name>.md``. The user may read and edit them by hand."""

    component_schema = LocalMemoryConfig
    component_provider_override = "max_ai.capabilities.memory.LocalMemory"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _to_config(self) -> LocalMemoryConfig:
        return LocalMemoryConfig(path=str(self.path))

    @classmethod
    def _from_config(cls, config: LocalMemoryConfig) -> t.Self:  # type: ignore[override]
        return cls(config.path)

    # -------- BACKEND HOOKS ---------------------------------------------------------
    async def _list(self, user_id: str) -> list[Fact]:
        return await asyncio.to_thread(self.read_folder, self.path / user_id)

    async def _get(self, user_id: str, name: str) -> Fact | None:
        return await asyncio.to_thread(self.read_file, self.path / user_id / f"{name}.md", True)

    async def _put(self, user_id: str, fact: Fact) -> None:
        file = self.path / user_id / f"{fact.name}.md"
        await asyncio.to_thread(self.write_file, file, self.text(fact))

    async def _remove(self, user_id: str, name: str) -> bool:
        file = self.path / user_id / f"{name}.md"
        existed = file.is_file()
        await asyncio.to_thread(file.unlink, missing_ok=True)
        return existed

    # -------- FILES -------------------------------------------------------------------
    @classmethod
    def read_folder(cls, folder: Path) -> list[Fact]:
        """The facts of a folder without their content; other files are not facts."""
        if not folder.is_dir():
            return []
        files = [file for file in folder.glob("*.md") if re.fullmatch(cls.NAME, file.stem)]
        facts = [cls.read_file(file, False) for file in files]
        return [fact for fact in facts if fact is not None]

    @staticmethod
    def read_file(file: Path, whole: bool) -> Fact | None:
        """The fact a file holds: the fields between its two ``---`` lines,
        then its content. A file written by hand without them is all content."""
        try:
            lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
        except FileNotFoundError:
            return None
        # 1. The header, when the file starts with one and closes it.
        fields: dict[str, str] = {}
        body = 0
        if lines and lines[0].strip() == "---":
            for number, line in enumerate(lines[1:], start=1):
                if line.strip() == "---":
                    body = number + 1
                    break
                key, _, value = line.partition(":")
                fields[key.strip()] = value.strip()
        if not body:
            fields = {}
        # 2. Its name is the file's: the header cannot say another one.
        return Fact(
            name=file.stem, type=fields.get("type", ""), description=fields.get("description", ""),
            content="\n".join(lines[body:]).strip() if whole else "",
        )

    @staticmethod
    def write_file(file: Path, text: str) -> None:
        """Written whole or not at all: a reader never sees half a fact."""
        file.parent.mkdir(parents=True, exist_ok=True)
        draft = file.with_name(file.name + ".tmp")
        draft.write_text(text, encoding="utf-8")
        os.replace(draft, file)
