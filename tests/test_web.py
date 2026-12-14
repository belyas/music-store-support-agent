from music_support.tools import web


def test_trim_results_keeps_short_snippets():
    response = {
        "results": [{"title": f"t{i}", "url": f"u{i}", "content": "x" * 2000, "raw": "..."} for i in range(5)]
    }
    trimmed = web.trim_results(response)
    assert len(trimmed) == 3
    assert trimmed[0] == {"title": "t0", "url": "u0", "snippet": "x" * web.SNIPPET_CHARS}


async def test_missing_api_key_is_reported(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert "not configured" in (await web.music_web_search.ainvoke({"query": "Miles Davis"}))["error"]


async def test_search_errors_do_not_raise(monkeypatch):
    class Broken:
        async def search(self, *args, **kwargs):
            raise RuntimeError("quota exceeded")

    monkeypatch.setenv("TAVILY_API_KEY", "test")
    monkeypatch.setattr(web, "get_tavily", Broken)
    assert "quota exceeded" in (await web.music_web_search.ainvoke({"query": "x"}))["error"]


async def test_search_returns_trimmed_results(monkeypatch):
    class Fake:
        async def search(self, query, max_results):
            return {"results": [{"title": query, "url": "https://example.com", "content": "bio"}]}

    monkeypatch.setenv("TAVILY_API_KEY", "test")
    monkeypatch.setattr(web, "get_tavily", Fake)
    assert await web.music_web_search.ainvoke({"query": "Gene Krupa"}) == [
        {"title": "Gene Krupa", "url": "https://example.com", "snippet": "bio"}
    ]
