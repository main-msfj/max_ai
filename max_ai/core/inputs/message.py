"""What the user says in a run, as the content of a message."""

from __future__ import annotations

import typing as t
from collections.abc import Sequence

from ..messages import ContentPart, MessageContent, TextPart
from .image import ImagePart

# What ``run`` takes: text, an image, or a list of texts, of images or of both, in order.
UserInput: t.TypeAlias = str | ImagePart | Sequence[str | ImagePart]


class InputMessage:
    """Turns what the user gave into the content of their message."""

    EMPTY: t.ClassVar[str] = "The message is empty: give text or an image."
    NO_VISION: t.ClassVar[str] = (
        "This model does not read images (supports_vision is False in its ModelConfig)."
    )

    @classmethod
    async def content(cls, given: UserInput, *, vision: bool) -> MessageContent:
        """``given`` ready for the conversation, each image made to fit. What
        cannot be sent is a ValueError, before anything is kept."""
        # 1. Only text: as it is.
        if isinstance(given, str):
            return given
        pieces = [given] if isinstance(given, ImagePart) else [piece for piece in given if piece]
        if not pieces:
            raise ValueError(cls.EMPTY)
        # 2. A model that does not read images gets none.
        if not vision and any(isinstance(piece, ImagePart) for piece in pieces):
            raise ValueError(cls.NO_VISION)
        # 3. Each piece in its place.
        parts: list[ContentPart] = []
        for piece in pieces:
            parts.append(TextPart(text=piece) if isinstance(piece, str) else await piece.fit())
        return parts


__all__ = ["InputMessage", "UserInput"]
