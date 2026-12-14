"""One async Postgres connection pool shared by every tool in the process."""

from __future__ import annotations

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from music_support.config import get_settings

_pool: AsyncConnectionPool | None = None


async def open_pool(database_url: str | None = None) -> AsyncConnectionPool:
    """Open the shared pool (idempotent). Called from the FastAPI lifespan."""
    global _pool
    if _pool is None:
        # open=False + explicit open(): psycopg warns if an async pool opens itself
        # in the constructor, because that needs a running event loop.
        _pool = AsyncConnectionPool(
            database_url or get_settings().database_url,
            min_size=1,
            max_size=10,
            kwargs={
                "row_factory": dict_row,  # rows come back as dicts, ready for JSON
                # The LangGraph Postgres checkpointer shares this pool and requires both:
                # autocommit so each checkpoint write is durable on its own, and
                # prepare_threshold=0 so prepared statements work through pooled connections.
                "autocommit": True,
                "prepare_threshold": 0,
            },
            open=False,
        )
        await _pool.open()
    return _pool


def is_open() -> bool:
    return _pool is not None


def get_pool() -> AsyncConnectionPool:
    if _pool is None:
        raise RuntimeError("Database pool is not open; call open_pool() first")
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


async def fetch_all(query: str, params: dict | tuple = ()) -> list[dict]:
    async with get_pool().connection() as conn:
        cursor = await conn.execute(query, params)
        return await cursor.fetchall()
