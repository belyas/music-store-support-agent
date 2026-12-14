"""Web search for music background the store's database doesn't have."""

from __future__ import annotations

import os
from functools import lru_cache

from langchain.tools import tool
from tavily import AsyncTavilyClient

from music_support.redis_ops.cache import cached

SNIPPET_CHARS = 500


@lru_cache(maxsize=1)
def get_tavily() -> AsyncTavilyClient:
    return AsyncTavilyClient()


def trim_results(response: dict, max_results: int = 3) -> list[dict]:
    """Keep only what the model needs. Raw Tavily responses are long, and every
    character lands in the conversation the model pays for on each later turn."""
    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": (r.get("content") or "")[:SNIPPET_CHARS],
        }
        for r in response.get("results", [])[:max_results]
    ]


@tool
@cached("web", ttl_seconds=6 * 3600)  # artist bios don't change hourly; saves paid searches
async def music_web_search(query: str) -> list[dict] | dict:
    """Search the web for background on artists, albums, bands or songs (biography,
    history, similar artists). Not for prices or availability: use the catalog tools."""
    if not os.getenv("TAVILY_API_KEY"):
        return {"error": "Web search is not configured."}
    try:
        return trim_results(await get_tavily().search(query, max_results=3))
    except Exception as exc:  # network or quota problems: tell the model, don't crash the turn
        return {"error": f"Web search failed: {exc}"}
