import os
import uuid

import fakeredis
import psycopg
import pytest
import redis

from music_support import config
from music_support.config import get_settings

# Tests must not see a developer's .env: it can switch the model provider, turn
# tracing back on or change limits, so a test passing locally could fail in CI
# (which has no .env), or the other way round. Settings come from defaults and
# from what each test sets.
config.load_dotenv = lambda *args, **kwargs: False


def _postgres_available() -> bool:
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=2):
            return True
    except psycopg.OperationalError:
        return False


# Tests marked `needs_postgres` run against the seeded database and are skipped
# (not failed) when no Postgres is reachable, so pure unit tests always run.
# In CI (CI=true) they never skip: a missing service must fail the build, not hide tests.
IN_CI = bool(os.getenv("CI"))
needs_postgres = pytest.mark.skipif(
    not IN_CI and not _postgres_available(), reason="PostgreSQL not reachable"
)


def _redis_available() -> bool:
    try:
        return redis.Redis.from_url(get_settings().redis_url, socket_timeout=2).ping()
    except redis.RedisError:
        return False


needs_redis = pytest.mark.skipif(not IN_CI and not _redis_available(), reason="Redis not reachable")


@pytest.fixture
def fake_redis():
    return fakeredis.aioredis.FakeRedis(decode_responses=True)


@pytest.fixture
def unique_key() -> str:
    return f"test:{uuid.uuid4().hex}"


@pytest.fixture
def settings_env(monkeypatch):
    """Override settings through env vars, e.g. ``settings_env(RATE_LIMIT_PER_MINUTE="2")``."""

    def apply(**values: str) -> None:
        for key, value in values.items():
            monkeypatch.setenv(key, value)
        get_settings.cache_clear()

    yield apply
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    # A local .env may enable LangSmith tracing; tests must stay offline and deterministic.
    for key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(scope="session")
async def db_pool():
    """Shared async pool for tests that hit the seeded Postgres database."""
    from music_support.db.pool import close_pool, open_pool

    pool = await open_pool()
    yield pool
    await close_pool()


@pytest.fixture(autouse=True)
def demo_login(monkeypatch):
    # Sign-in is off by default (DEMO_LOGIN); the tests use the demo accounts.
    monkeypatch.setenv("DEMO_LOGIN", "true")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def offline_classifier(monkeypatch):
    # The agent triages every message with a real LLM by default. Swap in the
    # scripted classifier so no test can reach a provider by accident.
    from music_support.agent import builder
    from tests.helpers import fake_classifier

    monkeypatch.setattr(builder, "build_classifier", fake_classifier)
