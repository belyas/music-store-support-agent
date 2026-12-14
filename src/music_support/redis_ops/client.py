"""The process-wide Redis client, registered by the FastAPI lifespan.

Tools are plain functions created at import time, so they can't receive the
client as an argument; they look it up here when they run.
"""

from __future__ import annotations

from redis.asyncio import Redis

_redis: Redis | None = None


def set_redis(client: Redis | None) -> None:
    global _redis
    _redis = client


def get_redis() -> Redis | None:
    return _redis
