"""The contract of a knowledge source: texts the agent can search, shared by
all the users of the agent. The agent only searches; the application adds them."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import typing as t
import warnings
from abc import ABC, abstractmethod

from pydantic import BaseModel

from ..core.blocks import KnowledgeBlock
from ..core.ranking import Ranking
from ..core.tokenizer import TokenCounter, default_counter
from ..errors.knowledge import KnowledgeError
from .capability import CoreAgentCapabilities
from .embedding import CoreEmbedding

SearchType = t.Literal["hybrid", "bm25"]


class CoreKnowledge(CoreAgentCapabilities[BaseModel], ABC):
    """A backend keeps the blocks with three hooks: ``_stored``, ``_put`` and
    ``_remove``. Adding, searching and cutting what is too long is done here.
    A backend with a search of its own writes ``_find`` too."""

    component_type = "knowledge"

    SEARCH_TOOL: t.ClassVar[str] = "search_knowledge"
    NAME: t.ClassVar[str] = r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}"  # the model picks a source by it
    MAX_TOP_K: t.ClassVar[int] = 100
    # What the model reads at the end of a block that was cut.
    CUT: t.ClassVar[str] = (
        "[This text was cut because it is too long: only its start is shown. "
        "The rest cannot be read here: say so when the answer may be in it.]"
    )
    BM25_WARNING: t.ClassVar[str] = (
        'search_type="bm25" compares whole words: it finds little in a language written '
        'without spaces (Chinese), and a question in one language does not find a text in '
        'another. "hybrid" also compares the meaning.'
    )
    NO_EMBEDDING: t.ClassVar[str] = (
        'search_type="hybrid" needs an embedding: pass embedding=..., install the local model '
        "(pip install 'maxai[embeddings]'), or use search_type=\"bm25\"."
    )

    def __init__(
        self,
        name: str,
        description: str,
        search_type: SearchType = "hybrid",
        top_k: int = 5,
        max_tokens: int = 2_000,
        min_score: float = 0.35,
        *,
        embedding: CoreEmbedding | None = None,
        tokenizer: TokenCounter | None = None,
    ) -> None:
        super().__init__()
        # 1. What the model reads of the source: its name and what it holds.
        if not re.fullmatch(self.NAME, name):
            raise KnowledgeError(f"knowledge name {name!r}: use letters, digits, '_' and '-', 64 at most")
        if not description.strip():
            raise KnowledgeError(f"knowledge {name} needs a description: the model reads it to know when to search")
        # 2. How it is searched: the developer says it, never the model.
        if search_type not in t.get_args(SearchType):
            raise KnowledgeError(f'knowledge {name}: search_type is "hybrid" or "bm25", not {search_type!r}')
        if not 1 <= top_k <= self.MAX_TOP_K:
            raise KnowledgeError(f"knowledge {name}: top_k goes from 1 to {self.MAX_TOP_K}")
        if max_tokens < 1:
            raise KnowledgeError(f"knowledge {name}: max_tokens must be 1 or more")
        if not -1 <= min_score <= 1:
            raise KnowledgeError(f"knowledge {name}: min_score goes from -1 to 1")
        self.name = name
        self.description = description.strip()
        self.search_type: SearchType = search_type
        self.top_k = top_k  # blocks one search gives
        self.max_tokens = max_tokens  # the most one block gives; a longer one is cut
        self.min_score = min_score  # "hybrid": how close in meaning a block must be to be given
        self.embedding = self.embedding_for(search_type, embedding)  # None for "bm25"
        self.tokenizer = tokenizer or default_counter()

    # -------- WHAT THE APPLICATION CALLS ------------------------------------------------
    async def add(self, text: str, metadata: dict[str, t.Any] | None = None, id: str | None = None) -> str:
        """Save ``text`` with its tokens counted and, for "hybrid", its vector;
        returns its id. Without ``id`` it is a hash of the text: adding the same
        text twice keeps one block. A long text is not split."""
        content = text.strip()
        if not content:
            raise KnowledgeError("add takes a text that is not empty")
        vector = await self.embedding.embed_one(content) if self.embedding is not None else None
        block = KnowledgeBlock(
            id=id or hashlib.sha256(content.encode()).hexdigest()[:16],
            content=content,
            tokens=self.tokenizer.count_text(content),
            metadata=metadata or {},
            vector=vector,
            model=self.embedding.model_id if self.embedding is not None else None,
        )
        await self._ensure_connected()
        await self._put(block)
        return block.id

    async def delete(self, id: str) -> bool:
        """Take one block out; False when it was not there."""
        await self._ensure_connected()
        return await self._remove(id)

    async def reembed(self) -> int:
        """Embed again, with this knowledge's embedding, the blocks another model
        embedded or that have no vector; how many. Call it on purpose after
        changing the embedding: a search never does it by itself."""
        if self.embedding is None:
            raise KnowledgeError(f'knowledge {self.name} searches with "bm25": it has no embedding')
        await self._ensure_connected()
        model = self.embedding.model_id
        stale = [block for block in await self._stored() if block.vector is None or block.model != model]
        vectors = await self.embedding.embed([block.content for block in stale])
        for block, vector in zip(stale, vectors, strict=True):
            await self._put(block.model_copy(update={"vector": vector, "model": model}))
        return len(stale)

    async def search(self, query: str, top_k: int | None = None) -> list[KnowledgeBlock]:
        """The blocks that answer ``query`` best, best first; one longer than
        ``max_tokens`` is cut and says so in its text."""
        if not query.strip():
            return []
        await self._ensure_connected()
        found = await self._find(query.strip(), top_k or self.top_k)
        return [self.fit(block) for block in found]

    # -------- BACKEND HOOKS ---------------------------------------------------------------
    @abstractmethod
    async def _stored(self) -> list[KnowledgeBlock]:
        """Every block of this source, whole."""

    @abstractmethod
    async def _put(self, block: KnowledgeBlock) -> None:
        """Save ``block`` in place of the one with its id, if any."""

    @abstractmethod
    async def _remove(self, id: str) -> bool:
        """Take the block out; False when it was not there."""

    async def _find(self, query: str, limit: int) -> list[KnowledgeBlock]:
        """Rank every stored block here; a backend that searches by itself writes its own."""
        blocks = {block.id: block for block in await self._stored()}
        if not blocks:
            return []
        # 1. By words: only the blocks that share one with the question have a score.
        words = {key: Ranking.words(block.content) for key, block in blocks.items()}
        shared = Ranking.bm25(Ranking.words(query), words)
        if self.embedding is None:
            return [blocks[key] for key in Ranking.best(shared)[:limit]]
        # 2. By meaning: only a block close enough is kept; a shared word alone is not enough.
        asked = await self.embedding.embed_one(query)
        close = Ranking.close(asked, {key: self.vector_of(block) for key, block in blocks.items()})
        kept = {key: score for key, score in close.items() if score >= self.min_score}
        # 3. Both orders become one: the words only move up what the meaning kept.
        order = Ranking.fuse(Ranking.best({key: shared[key] for key in kept if key in shared}), Ranking.best(kept))
        return [blocks[key] for key in order[:limit]]

    # -------- HELPERS ---------------------------------------------------------------------
    def vector_of(self, block: KnowledgeBlock) -> list[float]:
        """The block's vector, once it is sure the question's can be compared with it."""
        assert self.embedding is not None
        if block.vector is None or block.model != self.embedding.model_id:
            raise KnowledgeError(
                f"knowledge {self.name}: block {block.id} was embedded with {block.model or 'no model'} "
                f"and the search uses {self.embedding.model_id}. Call reembed() once."
            )
        return block.vector

    def fit(self, block: KnowledgeBlock) -> KnowledgeBlock:
        """``block`` as it is when it fits in ``max_tokens``; else its start, with the notice."""
        tokens = self.tokenizer.encode(block.content)
        if len(tokens) <= self.max_tokens:
            return block
        start = self.tokenizer.decode(tokens[: self.max_tokens])
        return block.model_copy(update={"content": f"{start}\n{self.CUT}", "cut": True})

    @classmethod
    def embedding_for(cls, search_type: SearchType, given: CoreEmbedding | None) -> CoreEmbedding | None:
        """What embeds for this way of searching: none for "bm25", the local model when none is given."""
        if search_type == "bm25":
            warnings.warn(cls.BM25_WARNING, stacklevel=4)
            return None
        if given is not None:
            return given
        if importlib.util.find_spec("fastembed") is None:
            raise KnowledgeError(cls.NO_EMBEDDING)
        from ..core.embeddings import FastEmbedEmbedding

        return FastEmbedEmbedding()


__all__ = ["CoreKnowledge", "SearchType"]
