import base64
import zlib
from pathlib import Path

import pytest
from langchain.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from music_support.agent.builder import build_support_agent
from music_support.agent.context_window import IMAGE_PLACEHOLDER, without_old_images
from music_support.api.attachments import MAX_IMAGE_BYTES, ImageAttachment, has_image, user_message
from tests.fakes import scripted
from tests.helpers import fake_classifier, make_app, running


def png(width: int = 1, height: int = 1) -> bytes:
    """A real, decodable PNG (one gray row per line), built with the standard library."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return len(body).to_bytes(4) + kind + body + zlib.crc32(kind + body).to_bytes(4)

    header = width.to_bytes(4) + height.to_bytes(4) + bytes([8, 0, 0, 0, 0])  # 8-bit grayscale
    pixels = zlib.compress(b"".join(b"\x00" + b"\x80" * width for _ in range(height)))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


def b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


PNG = b64(png())
IMAGE = {"mime_type": "image/png", "data": PNG}


def image_blocks(message) -> list[dict]:
    return [b for b in message.content_blocks if b.get("type") == "image"]


@pytest.mark.parametrize(
    "bad",
    [
        {"mime_type": "image/png", "data": "not base64!"},
        {"mime_type": "image/jpeg", "data": PNG},  # a PNG labeled as JPEG
        {"mime_type": "image/gif", "data": PNG},  # type not accepted
        {"mime_type": "application/pdf", "data": base64.b64encode(b"%PDF-1.7").decode()},
        {"mime_type": "image/png", "data": "A" * (MAX_IMAGE_BYTES * 2)},  # too large
        {"mime_type": "image/png", "data": b64(png()[:-12])},  # truncated: no IEND
        {
            "mime_type": "image/png",
            "data": b64(png() + b"\0" * (MAX_IMAGE_BYTES + 3 - len(png()))),
        },  # 3 bytes over
        {"mime_type": "image/png", "data": b64(png(width=9000))},  # too many pixels
        {"mime_type": "image/png", "data": b64(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)},  # signature only
        {"mime_type": "image/jpeg", "data": b64(b"\xff\xd8\xff\xe0" + b"\x00" * 64)},  # no end marker
        {
            "mime_type": "image/webp",
            "data": b64(b"RIFF" + (999).to_bytes(4, "little") + b"WEBPVP8 "),
        },  # bad size
    ],
)
def test_bad_attachments_are_rejected(bad):
    with pytest.raises(ValidationError):
        ImageAttachment(**bad)


def test_user_message_with_and_without_image():
    assert user_message("hi", None).content == "hi"
    message = user_message("is this charge right?", ImageAttachment(**IMAGE))
    assert message.text == "is this charge right?"
    assert image_blocks(message)[0]["mime_type"] == "image/png" and has_image(message)


def test_only_the_newest_user_message_keeps_its_image():
    old = user_message("first", ImageAttachment(**IMAGE))
    new = user_message("second", ImageAttachment(**IMAGE))
    trimmed = without_old_images([old, AIMessage("ok"), new])
    assert image_blocks(trimmed[0]) == [] and IMAGE_PLACEHOLDER["text"] in trimmed[0].text
    assert trimmed[0].text.startswith("first")
    assert len(image_blocks(trimmed[2])) == 1
    assert image_blocks(old)  # the original (saved) message is untouched


async def test_image_reaches_the_model_and_shows_in_history():
    model = scripted("I can see invoice 382 for $8.91.")
    app = make_app(agent_factory=lambda extra_tools: build_support_agent(
        model, checkpointer=InMemorySaver(), classifier=fake_classifier()
    ))  # fmt: skip
    async with running(app) as client:
        reply = (await client.post("/api/chat", json={"message": "Is this right?", "image": IMAGE})).json()
        assert reply["reply"] == "I can see invoice 382 for $8.91."
        history = (await client.get(f"/api/chat/{reply['thread_id']}/history")).json()

    [sent] = [m for m in model.calls[0]["messages"] if isinstance(m, HumanMessage)]
    assert image_blocks(sent)[0]["base64"] == PNG
    assert history["messages"][0] == {"role": "user", "text": "Is this right?", "image": True}
    assert history["messages"][1]["image"] is False


async def test_invalid_image_is_a_422():
    async with running(make_app("unused")) as client:
        response = await client.post(
            "/api/chat", json={"message": "hi", "image": {"mime_type": "image/png", "data": "x"}}
        )
    assert response.status_code == 422


FIXTURES = Path(__file__).parent / "fixtures"


def test_real_images_pass():
    ImageAttachment(**IMAGE)
    ImageAttachment(mime_type="image/png", data=b64(png(640, 480)))
    # Real encoder output (16x12, made with Pillow), not hand-built headers.
    ImageAttachment(mime_type="image/jpeg", data=b64((FIXTURES / "tiny.jpg").read_bytes()))
    ImageAttachment(mime_type="image/webp", data=b64((FIXTURES / "tiny.webp").read_bytes()))
