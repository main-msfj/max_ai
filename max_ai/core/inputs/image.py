"""An image in a message: its bytes, never larger than the model needs."""

from __future__ import annotations

import asyncio
import io
import typing as t

from PIL import ExifTags, Image, ImageOps
from pydantic import BaseModel, ConfigDict


class ImagePart(BaseModel):
    """An image of the user or of a tool. ``fit`` makes it ready to send."""

    MAX_SIDE: t.ClassVar[int] = 1200  # pixels of the longest side
    MAX_PIXELS: t.ClassVar[int] = 50_000_000  # a larger one is not opened: it would fill the memory
    QUALITY: t.ClassVar[int] = 85  # of a JPEG or a WebP made smaller
    TOKENS: t.ClassVar[int] = 1500  # what any image counts in the window
    FORMATS: t.ClassVar[dict[str, str]] = {
        "JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp", "GIF": "image/gif",
    }
    NOT_READ: t.ClassVar[str] = (
        "The image cannot be read: it must be a whole JPEG, PNG, WebP or GIF of at most 50 megapixels."
    )

    # In JSON the bytes are base64: that is how a session keeps them.
    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    type: t.Literal["image"] = "image"
    data: bytes
    mime_type: str = "image/png"  # ``fit`` sets the real one, read from the bytes

    async def fit(self) -> t.Self:
        """This image with its longest side at most ``MAX_SIDE``. A smaller
        one keeps its bytes; one that cannot be read is a ValueError."""
        # A damaged file makes Pillow fail in many ways: here all are one.
        try:
            data, mime_type = await asyncio.to_thread(self._fit, self.data)
        except Exception as error:
            raise ValueError(self.NOT_READ) from error
        return self.model_copy(update={"data": data, "mime_type": mime_type})

    @property
    def extension(self) -> str:
        """How a file with these bytes ends; asked of an image that ``fit`` could read."""
        with Image.open(io.BytesIO(self.data), formats=list(self.FORMATS)) as image:
            kind = image.format or ""
        return ".jpg" if kind in ("JPEG", "MPO") else f".{kind.lower()}"

    @classmethod
    def _fit(cls, data: bytes) -> tuple[bytes, str]:
        # 1. Opening reads only the header: the size is known before the pixels.
        with Image.open(io.BytesIO(data), formats=list(cls.FORMATS)) as image:
            # "MPO" is the JPEG of some phones, with a second picture inside.
            kind = "JPEG" if image.format == "MPO" else image.format or ""
            width, height = image.size
            if width * height > cls.MAX_PIXELS:
                raise ValueError(f"{width}x{height} pixels")

            # 2. The pixels: a file that was cut fails here.
            image.load()  # pyright: ignore[reportUnknownMemberType]

            # 3. Small, upright and a single picture: it goes as it came.
            several = getattr(image, "is_animated", False)
            turned = image.getexif().get(ExifTags.Base.Orientation, 1) != 1
            if max(width, height) <= cls.MAX_SIDE and not several and not turned:
                return data, cls.FORMATS[kind]

            # 4. Upright, as the phone meant it, and smaller; of several, the first picture.
            made = ImageOps.exif_transpose(image).convert("RGB" if kind == "JPEG" else "RGBA")
            made.thumbnail((cls.MAX_SIDE, cls.MAX_SIDE))

        # 5. In its own format; a GIF becomes a PNG, which keeps more colours.
        kind = "PNG" if kind == "GIF" else kind
        out = io.BytesIO()
        made.save(out, kind, quality=cls.QUALITY)
        return out.getvalue(), cls.FORMATS[kind]


__all__ = ["ImagePart"]
