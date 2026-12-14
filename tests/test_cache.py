import pytest
from redis import RedisError

from music_support.redis_ops.cache import RedisLLMCache, cached
from music_support.redis_ops.client import set_redis
from music_support.tools.catalog import search_catalog
from music_support.tools.policies import search_policies
from tests.fakes import scripted


@pytest.fixture
def redis(fake_redis):
    set_redis(fake_redis)
    yield fake_redis
    set_redis(None)


def counting(namespace="test"):
    calls = []

    @cached(namespace, ttl_seconds=60)
    async def lookup(query: str, limit: int = 3) -> list[str]:
        """Docstring survives."""
        calls.append((query, limit))
        return [query] * limit

    return lookup, calls


def test_cached_tools_keep_their_schema():
    assert set(search_catalog.args) == {"query", "limit"}
    assert "Search tracks" in search_catalog.description
    assert set(search_policies.args) == {"question"}


async def test_second_call_is_served_from_redis(redis):
    lookup, calls = counting()
    assert await lookup("jazz", limit=2) == ["jazz", "jazz"]
    assert await lookup("jazz", limit=2) == ["jazz", "jazz"]
    assert await lookup("rock", limit=2) == ["rock", "rock"]
    assert calls == [("jazz", 2), ("rock", 2)]
    keys = [k async for k in redis.scan_iter("cache:test:lookup:*")]
    assert len(keys) == 2
    assert all([0 < await redis.ttl(k) <= 60 for k in keys])


async def test_works_without_redis():
    set_redis(None)
    lookup, calls = counting()
    await lookup("jazz")
    await lookup("jazz")
    assert len(calls) == 2


async def test_redis_errors_fall_back_to_the_function(redis, monkeypatch):
    async def broken(*args, **kwargs):
        raise RedisError("down")

    monkeypatch.setattr(redis, "get", broken)
    lookup, calls = counting()
    assert await lookup("jazz") == ["jazz"] * 3
    assert len(calls) == 1


async def test_llm_cache_answers_repeat_prompt_without_the_model(redis):
    model = scripted("Refunds take 5-10 days.")
    model.cache = RedisLLMCache(ttl_seconds=60)
    first = await model.ainvoke("How long do refunds take?")
    # The script is now empty: a second real call would raise StopIteration.
    second = await model.ainvoke("How long do refunds take?")
    assert first.content == second.content == "Refunds take 5-10 days."
    assert [k async for k in redis.scan_iter("cache:llm:*")]
