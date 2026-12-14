"""Redis caches: tool results and LLM responses.

Both are best effort: if Redis is down or not configured, everything still
works, only slower and more expensive.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, ParamSpec, TypeVar

from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.load import dumps, loads
from redis import RedisError

from music_support.redis_ops.client import get_redis

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def cached(
    namespace: str, ttl_seconds: int
) -> Callable[[Callable[P, Awaitable[T]]], Callable[P, Awaitable[T]]]:
    """Cache an async function's JSON result in Redis, keyed by its arguments.

    Only use it for data that is the same for every user (catalog, policies,
    web search). Never for account tools: their result depends on who is signed
    in, which is not part of the arguments.
    """

    def decorate(func: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        # functools.wraps keeps the name, docstring and signature, which @tool reads
        # to build the tool's description and argument schema for the model.
        @functools.wraps(func)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            redis = get_redis()
            if redis is None:
                return await func(*args, **kwargs)
            key = f"cache:{namespace}:{func.__name__}:" + _digest(
                json.dumps([args, kwargs], sort_keys=True, default=str)
            )
            try:
                if (hit := await redis.get(key)) is not None:
                    return json.loads(hit)
            except RedisError:
                logger.warning("Redis unavailable; skipping cache read for %s", key)
                return await func(*args, **kwargs)

            result = await func(*args, **kwargs)
            try:
                await redis.set(key, json.dumps(result, default=str), ex=ttl_seconds)
            except RedisError:
                logger.warning("Redis unavailable; result of %s not cached", key)
            return result

        return wrapper

    return decorate


class RedisLLMCache(BaseCache):
    """Exact-match cache for chat model responses.

    The key is the full prompt (system prompt + whole conversation + tool results)
    plus the model settings and bound tools (``llm_string``). A hit therefore
    means an identical situation, e.g. two guests opening with the same FAQ
    question. Account answers contain that customer's own tool output in the
    prompt, so they can never be served to someone else.
    """

    def __init__(self, ttl_seconds: int = 3600) -> None:
        self.ttl_seconds = ttl_seconds

    @staticmethod
    def _key(prompt: str, llm_string: str) -> str:
        return "cache:llm:" + _digest(prompt, llm_string)

    async def alookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        if (redis := get_redis()) is None:
            return None
        try:
            raw = await redis.get(self._key(prompt, llm_string))
        except RedisError:
            return None
        # allowed_objects="core": only rebuild LangChain core classes (messages,
        # generations). Never deserialize arbitrary classes from a shared store.
        return loads(raw, allowed_objects="core") if raw else None

    async def aupdate(self, prompt: str, llm_string: str, return_val: Sequence[Any]) -> None:
        if (redis := get_redis()) is None:
            return
        try:
            await redis.set(self._key(prompt, llm_string), dumps(list(return_val)), ex=self.ttl_seconds)
        except RedisError:
            logger.warning("Redis unavailable; LLM response not cached")

    async def aclear(self, **kwargs: Any) -> None:
        if (redis := get_redis()) is not None:
            async for key in redis.scan_iter("cache:llm:*"):
                await redis.delete(key)

    # The app is fully async; the sync API is only here to satisfy BaseCache.
    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        return None

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        return None

    def clear(self, **kwargs: Any) -> None:
        return None
