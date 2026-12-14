"""Fixed-window rate limiting in Redis: N requests per key per window."""

from __future__ import annotations

from redis.asyncio import Redis


class RateLimitExceeded(Exception):
    def __init__(self, retry_after: int) -> None:
        super().__init__(f"Rate limit exceeded, retry in {retry_after}s")
        self.retry_after = retry_after


async def hit(redis: Redis, key: str, limit: int, window_seconds: int = 60) -> int:
    """Count one request for ``key``; raise ``RateLimitExceeded`` past ``limit``.

    Returns the number of requests made in the current window.
    """
    redis_key = f"ratelimit:{key}"
    # INCR and EXPIRE run in one MULTI/EXEC transaction. Sent separately, a crash
    # between them could leave a counter with no TTL that blocks the user forever.
    # EXPIRE ... NX only sets the TTL on the first hit, so the window does not
    # slide forward with every request.
    async with redis.pipeline(transaction=True) as pipe:
        pipe.incr(redis_key)
        pipe.expire(redis_key, window_seconds, nx=True)
        pipe.ttl(redis_key)
        count, _, ttl = await pipe.execute()

    if count > limit:
        raise RateLimitExceeded(retry_after=max(ttl, 1))
    return count
