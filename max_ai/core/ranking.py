"""Which texts answer a question best: by their words, by their meaning, or both."""

from __future__ import annotations

import math
import re
import typing as t
from collections import Counter

from .embeddings.vectors import cosine_similarity


class Ranking:
    """Scores are kept by the id of each text. A text that shares no word with
    the question has no word score at all."""

    K1: t.ClassVar[float] = 1.5  # BM25: how fast a repeated word stops counting
    B: t.ClassVar[float] = 0.75  # BM25: how much a long text is held back
    RRF: t.ClassVar[int] = 60  # fusion: how little the exact place in a list counts

    @staticmethod
    def words(text: str) -> list[str]:
        """The words of a text, in lower case. A language written without
        spaces (Chinese) gives whole phrases, so words alone find little there."""
        return re.findall(r"\w+", text.lower())

    @classmethod
    def bm25(cls, asked: list[str], texts: dict[str, list[str]]) -> dict[str, float]:
        """The BM25 score of each text that shares a word with the question."""
        # 1. In how many texts each asked word is, and how long a text is.
        wanted = set(asked)
        found = {key: Counter(word for word in words if word in wanted) for key, words in texts.items()}
        inside = Counter(word for counts in found.values() for word in counts)
        average = sum(len(words) for words in texts.values()) / len(texts) if texts else 0.0
        # 2. A rare word counts more; a word repeated in a long text counts less.
        scores: dict[str, float] = {}
        for key, counts in found.items():
            length = len(texts[key]) / average if average else 0.0
            score = 0.0
            for word, times in counts.items():
                rare = math.log(1 + (len(texts) - inside[word] + 0.5) / (inside[word] + 0.5))
                score += rare * times * (cls.K1 + 1) / (times + cls.K1 * (1 - cls.B + cls.B * length))
            if score > 0:
                scores[key] = score
        return scores

    @staticmethod
    def close(asked: list[float], vectors: dict[str, list[float]]) -> dict[str, float]:
        """How close in meaning each text is to the question (cosine, -1 to 1)."""
        return {key: cosine_similarity(asked, vector) for key, vector in vectors.items()}

    @staticmethod
    def best(scores: dict[str, float]) -> list[str]:
        """The ids, best first; two with the same score keep their order."""
        return sorted(scores, key=lambda key: scores[key], reverse=True)

    @classmethod
    def fuse(cls, *orders: list[str]) -> list[str]:
        """One order out of several: a text high in any of them ends high
        (reciprocal rank fusion). Their scores are not compared, only the places."""
        points: dict[str, float] = {}
        for order in orders:
            for place, key in enumerate(order):
                points[key] = points.get(key, 0.0) + 1 / (cls.RRF + place + 1)
        return cls.best(points)
