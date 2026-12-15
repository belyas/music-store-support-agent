"""Catalog tools: search the store's tracks, albums, artists and best sellers.

Every query is parameterized (%(name)s placeholders); the model only ever
supplies values, never SQL, so it cannot read or change anything else.
"""

from __future__ import annotations

from langchain.tools import tool

from music_support.db.pool import fetch_all
from music_support.redis_ops.cache import cached

MAX_RESULTS = 20
# The catalog only changes when the store adds music; ten minutes of staleness is fine.
CATALOG_TTL = 600


def format_duration(milliseconds: int) -> str:
    minutes, seconds = divmod(round(milliseconds / 1000), 60)
    return f"{minutes}:{seconds:02d}"


def _with_duration(rows: list[dict]) -> list[dict]:
    for row in rows:
        row["duration"] = format_duration(row.pop("milliseconds"))
    return rows


@tool
@cached("catalog", CATALOG_TTL)
async def search_catalog(query: str, limit: int = 10) -> list[dict]:
    """Search tracks by track name, album title or artist name. Returns price and duration."""
    rows = await fetch_all(
        """
        SELECT t.track_id, t.name AS track, al.title AS album, ar.name AS artist,
               g.name AS genre, t.unit_price::float AS price, t.milliseconds
        FROM track t
        JOIN album al USING (album_id)
        JOIN artist ar USING (artist_id)
        LEFT JOIN genre g USING (genre_id)
        WHERE t.name ILIKE %(pattern)s OR al.title ILIKE %(pattern)s OR ar.name ILIKE %(pattern)s
        ORDER BY ar.name, al.title, t.track_id
        LIMIT %(limit)s
        """,
        # Clamp the limit: the model sometimes asks for "all", which would flood the context.
        {"pattern": f"%{query}%", "limit": min(max(limit, 1), MAX_RESULTS)},
    )
    return _with_duration(rows)


@tool
@cached("catalog", CATALOG_TTL)
async def get_album(title: str) -> dict:
    """Get an album's artist, full track list and total price, by album title."""
    rows = await fetch_all(
        """
        SELECT al.title AS album, ar.name AS artist, t.name AS track,
               t.unit_price::float AS price, t.milliseconds
        FROM album al
        JOIN artist ar USING (artist_id)
        JOIN track t USING (album_id)
        WHERE al.album_id = (SELECT album_id FROM album WHERE title ILIKE %(pattern)s
                             ORDER BY length(title) LIMIT 1)
        ORDER BY t.track_id
        """,
        {"pattern": f"%{title}%"},
    )
    if not rows:
        return {"error": f"No album matching '{title}'"}
    tracks = _with_duration(rows)
    return {
        "album": tracks[0]["album"],
        "artist": tracks[0]["artist"],
        "track_count": len(tracks),
        "total_price": round(sum(t["price"] for t in tracks), 2),
        "tracks": [{"track": t["track"], "price": t["price"], "duration": t["duration"]} for t in tracks],
    }


@tool
@cached("catalog", CATALOG_TTL)
async def best_sellers(genre: str | None = None, limit: int = 10) -> list[dict]:
    """List the best-selling tracks with album, price and duration, optionally within one genre (e.g. 'Jazz', 'Rock')."""
    # Return every field an answer needs, so the model never follows up with a search per title.
    rows = await fetch_all(
        """
        SELECT t.track_id, t.name AS track, al.title AS album, ar.name AS artist, g.name AS genre,
               t.unit_price::float AS price, t.milliseconds, sum(il.quantity)::int AS copies_sold
        FROM invoice_line il
        JOIN track t USING (track_id)
        JOIN album al USING (album_id)
        JOIN artist ar USING (artist_id)
        JOIN genre g USING (genre_id)
        WHERE %(genre)s::text IS NULL OR g.name ILIKE %(genre)s
        GROUP BY t.track_id, al.title, ar.name, g.name
        ORDER BY copies_sold DESC, t.name
        LIMIT %(limit)s
        """,
        {"genre": genre, "limit": min(max(limit, 1), MAX_RESULTS)},
    )
    return _with_duration(rows)


@tool
@cached("catalog", CATALOG_TTL)
async def list_genres() -> list[str]:
    """List every music genre the store sells."""
    return [row["name"] for row in await fetch_all("SELECT name FROM genre ORDER BY name")]


CATALOG_TOOLS = [search_catalog, get_album, best_sellers, list_genres]
