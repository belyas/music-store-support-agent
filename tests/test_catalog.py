from langchain.messages import ToolMessage

from music_support.agent.specialists import build_catalog_agent
from music_support.tools.catalog import best_sellers, format_duration, get_album, list_genres, search_catalog
from tests.conftest import needs_postgres
from tests.fakes import scripted, tool_call


def test_format_duration():
    assert format_duration(343719) == "5:44"
    assert format_duration(59_600) == "1:00"


@needs_postgres
async def test_search_catalog_matches_artist(db_pool):
    rows = await search_catalog.ainvoke({"query": "AC/DC", "limit": 3})
    assert len(rows) == 3
    assert {r["artist"] for r in rows} == {"AC/DC"}
    assert rows[0]["price"] == 0.99 and ":" in rows[0]["duration"]


@needs_postgres
async def test_search_catalog_clamps_limit(db_pool):
    assert len(await search_catalog.ainvoke({"query": "a", "limit": 1000})) == 20


@needs_postgres
async def test_get_album_totals_tracks(db_pool):
    album = await get_album.ainvoke({"title": "Let There Be Rock"})
    assert album["artist"] == "AC/DC"
    assert album["track_count"] == 8
    assert album["total_price"] == 7.92


@needs_postgres
async def test_get_album_unknown(db_pool):
    assert "error" in await get_album.ainvoke({"title": "zzz-no-such-album"})


@needs_postgres
async def test_best_sellers_by_genre(db_pool):
    rows = await best_sellers.ainvoke({"genre": "Jazz", "limit": 5})
    assert len(rows) == 5 and {r["genre"] for r in rows} == {"Jazz"}
    assert rows == sorted(rows, key=lambda r: -r["copies_sold"])
    assert {"album", "price", "duration"} <= rows[0].keys()


@needs_postgres
async def test_sql_injection_is_just_a_search_term(db_pool):
    assert await search_catalog.ainvoke({"query": "'; DROP TABLE track; --"}) == []
    assert "Rock" in await list_genres.ainvoke({})


@needs_postgres
async def test_agent_answers_with_catalog_tool(db_pool):
    model = scripted(tool_call("search_catalog", {"query": "Let There Be Rock", "limit": 2}), "Found it!")
    result = await build_catalog_agent(model).ainvoke(
        {"messages": [("user", "Do you sell Let There Be Rock?")]}
    )
    tool_message = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "AC/DC" in tool_message.content
    assert result["messages"][-1].text == "Found it!"
