"""What the user says in a run, as the content of a message."""

from __future__ import annotations

import typing as t
from collections.abc import Awaitable, Callable, Sequence

from ..messages import HARNESS_TAG, ContentPart, MessageContent, TextPart
from .image import ImagePart

# What ``run`` takes: text, an image, or a list of texts, of images or of both, in order.
UserInput: t.TypeAlias = str | ImagePart | Sequence[str | ImagePart]


class InputMessage:
    """Turns what the user gave into the content of their message."""

    EMPTY: t.ClassVar[str] = "The message is empty: give text or an image."
    NO_VISION: t.ClassVar[str] = (
        "This model does not read images (supports_vision is False in its ModelConfig)."
    )
    SAVED: t.ClassVar[str] = f"{HARNESS_TAG} The image above is saved at {{path}}"
    NOT_SAVED: t.ClassVar[str] = (
        f"{HARNESS_TAG} The image above is not saved as a file: you can see it, but no tool can "
        "open it. If the task needs the file, tell the user."
    )

    @classmethod
    async def content(
        cls, given: UserInput, *, vision: bool,
        save: Callable[[ImagePart], Awaitable[str | None]],
    ) -> MessageContent:
        """``given`` ready for the conversation, each image made to fit and
        followed by where ``save`` left it, as it came. What cannot be sent is
        a ValueError, before anything is kept."""
        # 1. Only text: as it is.
        if isinstance(given, str):
            return given
        pieces = [given] if isinstance(given, ImagePart) else [piece for piece in given if piece]
        if not pieces:
            raise ValueError(cls.EMPTY)
        # 2. A model that does not read images gets none.
        if not vision and any(isinstance(piece, ImagePart) for piece in pieces):
            raise ValueError(cls.NO_VISION)
        # 3. All the images are read before the first one is saved.
        ready = [piece if isinstance(piece, str) else await piece.fit() for piece in pieces]
        # 4. Each piece in its place, and after an image, where its file is.
        parts: list[ContentPart] = []
        for piece, fitted in zip(pieces, ready, strict=True):
            if isinstance(piece, str) or isinstance(fitted, str):
                parts.append(TextPart(text=str(piece)))
                continue
            path = await save(piece)
            note = cls.SAVED.format(path=path) if path else cls.NOT_SAVED
            parts += [fitted, TextPart(text=note)]
        return parts


__all__ = ["InputMessage", "UserInput"]
