"""Policy lookup: semantic search over the store handbook (RAG)."""

from __future__ import annotations

from langchain.tools import tool

from music_support.rag import store
from music_support.redis_ops.cache import cached


@tool
@cached("policies", ttl_seconds=3600)  # also saves the embedding API call on repeats
async def search_policies(question: str) -> list[dict]:
    """Search the store's customer policies (refunds, billing, downloads, account,
    privacy, gift cards, support hours). Use it before answering any policy question,
    and mention the section you relied on."""
    # Look up store.TABLE at call time (not import time) so tests can point it elsewhere.
    return await store.search(question, k=4, table=store.TABLE)
