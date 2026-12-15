"""Image attachments: a receipt, a bank statement or an error screenshot.

The browser sends the image as base64 inside the JSON body. It is checked here
(type, real image bytes, size) before it reaches the model.
"""

from __future__ import annotations

import base64
import binascii
from typing import Literal

from langchain.messages import HumanMessage
from pydantic import BaseModel, Field, model_validator

MAX_IMAGE_BYTES = 3 * 1024 * 1024
MAX_SIDE_PIXELS = 8000  # larger screenshots are useless to the model and costly to send

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_END = b"\x00\x00\x00\x00IEND\xaeB`\x82"  # the fixed 12-byte IEND chunk every PNG ends with


# ponytail: structural checks, not a full decode. They reject non-images, mislabeled
# files and truncated uploads with no image library; a crafted file with valid framing
# but broken pixel data still gets through to the provider, which rejects it. Add a
# real decoder (Pillow's verify()) if that ever matters.
def _check_png(raw: bytes) -> None:
    # The first chunk must be IHDR (13 bytes): width and height are its first 8 bytes.
    if raw[:8] != PNG_SIGNATURE or raw[12:16] != b"IHDR" or not raw.endswith(PNG_END):
        raise ValueError("The file is not a complete PNG image.")
    width, height = int.from_bytes(raw[16:20]), int.from_bytes(raw[20:24])
    if not (0 < width <= MAX_SIDE_PIXELS and 0 < height <= MAX_SIDE_PIXELS):
        raise ValueError(f"Images must be at most {MAX_SIDE_PIXELS} pixels on each side.")


def _check_jpeg(raw: bytes) -> None:
    # Start-of-image and end-of-image markers.
    if raw[:3] != b"\xff\xd8\xff" or not raw.rstrip(b"\x00").endswith(b"\xff\xd9"):
        raise ValueError("The file is not a complete JPEG image.")


def _check_webp(raw: bytes) -> None:
    # RIFF header: the little-endian size after "RIFF" counts every byte after it.
    if raw[:4] != b"RIFF" or raw[8:12] != b"WEBP" or int.from_bytes(raw[4:8], "little") != len(raw) - 8:
        raise ValueError("The file is not a complete WebP image.")


CHECKS = {"image/png": _check_png, "image/jpeg": _check_jpeg, "image/webp": _check_webp}


class ImageAttachment(BaseModel):
    mime_type: Literal["image/png", "image/jpeg", "image/webp"]
    # Rejects huge bodies before decoding; the exact byte limit is checked below
    # (base64 rounds up to 4-character groups, so this alone allows a few bytes more).
    data: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)

    @model_validator(mode="after")
    def check_image(self) -> ImageAttachment:
        try:
            raw = base64.b64decode(self.data, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("Image data is not valid base64.") from error
        if len(raw) > MAX_IMAGE_BYTES:
            raise ValueError("Images must be 3 MB or smaller.")
        CHECKS[self.mime_type](raw)
        return self


def user_message(text: str, image: ImageAttachment | None) -> HumanMessage:
    """A plain text message, or text plus an image as LangChain content blocks."""
    if image is None:
        return HumanMessage(text)
    # Standard content blocks: each provider integration (Gemini, OpenAI, ...)
    # converts them to its own image format.
    return HumanMessage(
        content_blocks=[
            {"type": "text", "text": text},
            {"type": "image", "base64": image.data, "mime_type": image.mime_type},
        ]
    )


def has_image(message: HumanMessage) -> bool:
    return any(block.get("type") == "image" for block in message.content_blocks)
