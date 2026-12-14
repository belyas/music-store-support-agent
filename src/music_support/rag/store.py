"""A minimal pgvector store: one table of text chunks with their embeddings.

Why not a LangChain vector store class? Queries go through the app's existing
psycopg pool, and the SQL below shows exactly what pgvector does.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from psycopg import sql

from music_support.config import get_settings
from music_support.db.pool import get_pool

TABLE = "policy_chunk"
# Gemini embeddings are 3072-dimensional by default; pgvector's HNSW index only
# supports up to 2000. Gemini can shorten them (Matryoshka embeddings) with little
# quality loss, so we ask for 768.
DIMENSIONS = 768


@dataclass(frozen=True)
class Chunk:
    source: str
    section: str
    content: str


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    return GoogleGenerativeAIEmbeddings(
        model=get_settings().embedding_model, output_dimensionality=DIMENSIONS
    )


def to_vector(values: list[float]) -> str:
    # pgvector accepts the text form '[0.1,0.2,...]'; the query casts it with ::vector.
    # Sending text avoids registering a custom psycopg type adapter.
    return "[" + ",".join(f"{v:.7f}" for v in values) + "]"


async def ensure_table(table: str = TABLE) -> None:
    async with get_pool().connection() as conn:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute(
            sql.SQL(
                """
                CREATE TABLE IF NOT EXISTS {table} (
                    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    source text NOT NULL,
                    section text NOT NULL,
                    content text NOT NULL,
                    embedding vector({dims}) NOT NULL
                )
                """
            ).format(table=sql.Identifier(table), dims=sql.Literal(DIMENSIONS))
        )
        # HNSW: an approximate nearest-neighbour index, so search stays fast as the
        # table grows. vector_cosine_ops must match the <=> (cosine distance)
        # operator used in search(), or Postgres will not use the index.
        await conn.execute(
            sql.SQL(
                "CREATE INDEX IF NOT EXISTS {index} ON {table} USING hnsw (embedding vector_cosine_ops)"
            ).format(index=sql.Identifier(f"{table}_embedding_idx"), table=sql.Identifier(table))
        )


async def replace_source(source: str, chunks: list[Chunk], table: str = TABLE) -> int:
    """Swap every chunk of ``source`` for ``chunks``. Returns how many were stored."""
    vectors = await get_embeddings().aembed_documents([c.content for c in chunks])
    async with get_pool().connection() as conn, conn.transaction():
        # One transaction: searches never see a half-replaced handbook.
        await conn.execute(
            sql.SQL("DELETE FROM {table} WHERE source = %s").format(table=sql.Identifier(table)), (source,)
        )
        async with conn.cursor() as cursor:
            await cursor.executemany(
                sql.SQL(
                    "INSERT INTO {table} (source, section, content, embedding) VALUES (%s, %s, %s, %s::vector)"
                ).format(table=sql.Identifier(table)),
                [
                    (c.source, c.section, c.content, to_vector(v))
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )
    return len(chunks)


async def search(query: str, k: int = 4, table: str = TABLE) -> list[dict]:
    """The ``k`` chunks closest in meaning to ``query``, best first."""
    vector = to_vector(await get_embeddings().aembed_query(query))
    async with get_pool().connection() as conn:
        cursor = await conn.execute(
            sql.SQL(
                """
                SELECT section, content, round((1 - (embedding <=> %(v)s::vector))::numeric, 3)::float AS similarity
                FROM {table}
                ORDER BY embedding <=> %(v)s::vector  -- cosine distance: smaller is closer
                LIMIT %(k)s
                """
            ).format(table=sql.Identifier(table)),
            {"v": vector, "k": k},
        )
        return await cursor.fetchall()
