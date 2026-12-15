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
# The first bytes of each accepted format. Checking them stops a mislabeled file
# (or a non-image) from being sent to the model as an image.
SIGNATURES = {
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/webp": (b"RIFF",),
}


class ImageAttachment(BaseModel):
    mime_type: Literal["image/png", "image/jpeg", "image/webp"]
    # base64 grows data by 4/3, so this caps the decoded image at MAX_IMAGE_BYTES.
    data: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)

    @model_validator(mode="after")
    def check_image(self) -> ImageAttachment:
        try:
            raw = base64.b64decode(self.data, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("Image data is not valid base64.") from error
        if not raw.startswith(SIGNATURES[self.mime_type]) or (
            self.mime_type == "image/webp" and raw[8:12] != b"WEBP"
        ):
            raise ValueError(f"The file is not a {self.mime_type} image.")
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
