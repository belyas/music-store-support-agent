import pytest
from psycopg import sql

from music_support.rag import store
from music_support.rag.ingest import HANDBOOK, split_markdown
from music_support.tools.policies import search_policies
from tests.conftest import needs_postgres
from tests.fakes import HashEmbeddings

TEST_TABLE = "policy_chunk_test"


def test_split_keeps_heading_path_as_section():
    chunks = split_markdown(HANDBOOK.read_text(), "handbook.md")
    sections = {c.section for c in chunks}
    assert "Refunds > Refund eligibility" in sections
    assert all(len(c.content) <= 900 for c in chunks)
    eligibility = next(c for c in chunks if c.section == "Refunds > Refund eligibility")
    assert "Duplicate charges" in eligibility.content


def test_to_vector_literal():
    assert store.to_vector([0.5, -1.0]) == "[0.5000000,-1.0000000]"


@pytest.fixture
async def test_store(db_pool, monkeypatch):
    # Fake, deterministic embeddings in a throwaway table: no API calls, and the
    # real policy_chunk table is never touched.
    monkeypatch.setattr(store, "get_embeddings", lambda: HashEmbeddings(store.DIMENSIONS))
    monkeypatch.setattr(store, "TABLE", TEST_TABLE)
    await store.ensure_table(TEST_TABLE)
    yield
    async with db_pool.connection() as conn:
        await conn.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(TEST_TABLE)))


@needs_postgres
async def test_replace_and_search(test_store):
    chunks = split_markdown(HANDBOOK.read_text(), "handbook.md")
    assert await store.replace_source("handbook.md", chunks, TEST_TABLE) == len(chunks)
    # Re-ingesting replaces instead of duplicating.
    assert await store.replace_source("handbook.md", chunks, TEST_TABLE) == len(chunks)

    target = next(c for c in chunks if c.section == "Gift cards")
    # Same text -> same fake embedding -> cosine similarity 1.0, ranked first.
    best = (await store.search(target.content, k=3, table=TEST_TABLE))[0]
    assert best["section"] == "Gift cards" and best["similarity"] == pytest.approx(1.0)


@needs_postgres
async def test_policy_tool_uses_current_table(test_store):
    chunks = split_markdown(HANDBOOK.read_text(), "handbook.md")
    await store.replace_source("handbook.md", chunks, TEST_TABLE)
    results = await search_policies.ainvoke({"question": chunks[3].content})
    assert len(results) == 4 and results[0]["content"] == chunks[3].content
