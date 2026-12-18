import io
import struct
import zlib

import pytest
from PIL import Image

from max_ai.core.inputs.image import ImagePart
from max_ai.core.inputs.message import InputMessage
from max_ai.core.messages import TextPart, UserMessage


def made(size, kind="PNG", mode="RGB", **save) -> bytes:
    out = io.BytesIO()
    Image.new(mode, size, "red").save(out, kind, **save)
    return out.getvalue()


async def nowhere(image: ImagePart) -> str | None:
    return None


NOTE = TextPart(text=InputMessage.NOT_SAVED)


def opened(part: ImagePart) -> Image.Image:
    return Image.open(io.BytesIO(part.data))


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "WEBP"])
async def test_a_large_image_is_made_smaller_in_its_own_format(kind):
    part = await ImagePart(data=made((4000, 3000), kind)).fit()
    assert opened(part).size == (1200, 900) and part.mime_type == ImagePart.FORMATS[kind]


async def test_a_small_image_keeps_its_bytes_and_gets_its_real_type():
    data = made((800, 600), "JPEG")
    part = await ImagePart(data=data).fit()
    assert part.data == data and part.mime_type == "image/jpeg"
    assert (await part.fit()) == part


async def test_a_photo_taken_sideways_is_turned_upright():
    exif = Image.Exif()
    exif[274] = 6
    part = await ImagePart(data=made((4000, 3000), "JPEG", exif=exif)).fit()
    assert opened(part).size == (900, 1200)


async def test_an_animation_becomes_its_first_frame():
    frames = [Image.new("RGB", (300, 200), colour) for colour in ("red", "blue")]
    out = io.BytesIO()
    frames[0].save(out, "GIF", save_all=True, append_images=frames[1:])
    part = await ImagePart(data=out.getvalue()).fit()
    assert part.mime_type == "image/png"
    assert opened(part).convert("RGB").getpixel((5, 5)) == (255, 0, 0)


@pytest.mark.parametrize("data", [b"", b"not an image", b"<svg/>", made((4000, 3000))[:900], made((50, 50), "BMP")])
async def test_what_is_not_a_whole_image_of_a_known_format_is_refused(data):
    with pytest.raises(ValueError, match="cannot be read"):
        await ImagePart(data=data).fit()


async def test_an_image_of_too_many_pixels_is_refused_before_it_is_opened(monkeypatch):
    monkeypatch.setattr(ImagePart, "MAX_PIXELS", 100)
    with pytest.raises(ValueError, match="at most 50 megapixels"):
        await ImagePart(data=made((20, 20))).fit()


async def test_text_and_images_keep_their_order_and_are_saved():
    image = ImagePart(data=made((1500, 100)))
    content = await InputMessage.content(["before", image, "after"], vision=True, save=nowhere)
    assert [type(part) for part in content] == [TextPart, ImagePart, TextPart, TextPart]
    message = UserMessage(source="ana", content=content)
    assert UserMessage.model_validate_json(message.model_dump_json()) == message
    assert len(await InputMessage.content(image, vision=True, save=nowhere)) == 2


async def test_text_alone_stays_text_and_what_cannot_be_sent_says_why():
    assert await InputMessage.content("hi", vision=False, save=nowhere) == "hi"
    with pytest.raises(ValueError, match="does not read images"):
        await InputMessage.content(["hi", ImagePart(data=b"x")], vision=False, save=nowhere)
    with pytest.raises(ValueError, match="empty"):
        await InputMessage.content([], vision=True, save=nowhere)


async def test_a_small_photo_taken_sideways_is_turned_too():
    exif = Image.Exif()
    exif[274] = 6
    part = await ImagePart(data=made((800, 600), "JPEG", exif=exif)).fit()
    assert opened(part).size == (600, 800)


@pytest.mark.parametrize("size", [(800, 600), (4000, 3000)])
async def test_a_phone_photo_that_holds_two_pictures_is_a_jpeg(size):
    out = io.BytesIO()
    first, second = Image.new("RGB", size, "red"), Image.new("RGB", size, "blue")
    first.save(out, "MPO", save_all=True, append_images=[second])
    part = await ImagePart(data=out.getvalue()).fit()
    assert part.mime_type == "image/jpeg" and opened(part).format == "JPEG"


async def test_a_list_may_hold_only_images_or_only_texts():
    photos = [ImagePart(data=made((50, 50))), ImagePart(data=made((60, 60)))]
    assert await InputMessage.content(photos, vision=True, save=nowhere) == [photos[0], NOTE, photos[1], NOTE]
    words = await InputMessage.content(["one", "two"], vision=False, save=nowhere)
    assert words == [TextPart(text="one"), TextPart(text="two")]


async def test_an_empty_text_next_to_an_image_is_not_sent():
    image = ImagePart(data=made((50, 50)))
    assert await InputMessage.content(["", image], vision=True, save=nowhere) == [image, NOTE]
    with pytest.raises(ValueError, match="empty"):
        await InputMessage.content([""], vision=True, save=nowhere)


async def test_an_image_with_broken_metadata_is_refused_like_any_damaged_one():
    body = b"eXIf" + bytes(range(8))
    chunk = struct.pack(">I", 8) + body + struct.pack(">I", zlib.crc32(body))
    whole = made((800, 600))
    with pytest.raises(ValueError, match="cannot be read"):
        await ImagePart(data=whole[:33] + chunk + whole[33:]).fit()  # 33: after the header


async def test_an_image_is_saved_as_it_came_and_only_when_all_can_be_read():
    given: list[bytes] = []

    async def save(image: ImagePart) -> str:
        given.append(image.data)
        return f"/w/{len(given)}{image.extension}"

    large = ImagePart(data=made((3000, 100), "JPEG"))
    with pytest.raises(ValueError, match="cannot be read"):
        await InputMessage.content([large, ImagePart(data=b"x")], vision=True, save=save)
    assert given == []
    content = await InputMessage.content([large], vision=True, save=save)
    assert given == [large.data] and content[0].data != large.data
    assert content[1].text == "[harness] The image above is saved at /w/1.jpg"
