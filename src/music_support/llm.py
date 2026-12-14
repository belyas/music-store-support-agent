"""Chat model factory: every agent in the app gets its model from here."""

from __future__ import annotations

from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from music_support.config import get_settings
from music_support.redis_ops.cache import RedisLLMCache

LLM_CACHE = RedisLLMCache(ttl_seconds=3600)


def get_chat_model(model: str | None = None, **kwargs: Any) -> BaseChatModel:
    # A few retries ride out short provider rate limits (HTTP 429).
    kwargs.setdefault("max_retries", 3)
    # Identical prompts (e.g. a repeated FAQ question) are answered from Redis.
    kwargs.setdefault("cache", LLM_CACHE)
    return init_chat_model(model or get_settings().model, **kwargs)
