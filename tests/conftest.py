import psycopg
import pytest

from music_support.config import get_settings


def _postgres_available() -> bool:
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=2):
            return True
    except psycopg.OperationalError:
        return False


# Tests marked `needs_postgres` run against the seeded database and are skipped
# (not failed) when no Postgres is reachable, so pure unit tests always run.
needs_postgres = pytest.mark.skipif(not _postgres_available(), reason="PostgreSQL not reachable")


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    # A local .env may enable LangSmith tracing; tests must stay offline and deterministic.
    for key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(key, raising=False)
