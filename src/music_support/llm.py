"""Chat model factory: every agent in the app gets its model from here."""

from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from music_support.config import get_settings


def get_chat_model(model: str | None = None, **kwargs: Any) -> BaseChatModel:
    # A few retries ride out short provider rate limits (HTTP 429).
    kwargs.setdefault("max_retries", 3)
    return init_chat_model(model or get_settings().model, **kwargs)
