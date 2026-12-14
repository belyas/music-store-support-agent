import pytest
from redis.asyncio import Redis

from music_support.config import get_settings
from music_support.redis_ops.rate_limit import RateLimitExceeded, hit
from tests.conftest import needs_redis


async def test_allows_up_to_limit_then_blocks(fake_redis):
    assert [await hit(fake_redis, "user", limit=3) for _ in range(3)] == [1, 2, 3]
    with pytest.raises(RateLimitExceeded) as exc:
        await hit(fake_redis, "user", limit=3)
    assert 0 < exc.value.retry_after <= 60


async def test_keys_are_independent(fake_redis):
    await hit(fake_redis, "alice", limit=1)
    assert await hit(fake_redis, "bob", limit=1) == 1


async def test_window_ttl_is_set_once(fake_redis):
    await hit(fake_redis, "user", limit=5, window_seconds=60)
    await fake_redis.expire("ratelimit:user", 10)  # pretend 50s have passed
    await hit(fake_redis, "user", limit=5, window_seconds=60)
    # NX keeps the original window instead of extending it on every request.
    assert await fake_redis.ttl("ratelimit:user") <= 10


@needs_redis
async def test_against_real_redis(unique_key):
    redis = Redis.from_url(get_settings().redis_url, decode_responses=True)
    try:
        assert await hit(redis, unique_key, limit=1, window_seconds=5) == 1
        with pytest.raises(RateLimitExceeded):
            await hit(redis, unique_key, limit=1, window_seconds=5)
        assert 0 < await redis.ttl(f"ratelimit:{unique_key}") <= 5
    finally:
        await redis.delete(f"ratelimit:{unique_key}")
        await redis.aclose()
