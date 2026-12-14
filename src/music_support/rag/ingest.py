"""Split the policy handbook into chunks, embed them and store them in pgvector.

Run after seeding the database, and again whenever the handbook changes::

    uv run python -m music_support.rag.ingest
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from music_support.db.pool import close_pool, open_pool
from music_support.rag.store import Chunk, ensure_table, replace_source

HANDBOOK = Path(__file__).resolve().parents[3] / "data" / "policies" / "handbook.md"


def split_markdown(text: str, source: str) -> list[Chunk]:
    # First split on headings so no chunk mixes two policies, then cap the size of
    # long sections. The heading path ("Refunds > Refund eligibility") is kept as
    # the chunk's section, so answers can cite where a rule comes from.
    by_heading = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "title"), ("##", "section"), ("###", "topic")]
    ).split_text(text)
    sized = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120).split_documents(by_heading)
    return [
        Chunk(
            source=source,
            section=" > ".join(doc.metadata[k] for k in ("section", "topic") if k in doc.metadata)
            or doc.metadata.get("title", source),
            content=doc.page_content,
        )
        for doc in sized
    ]


async def ingest(path: Path = HANDBOOK) -> int:
    await ensure_table()
    return await replace_source(path.name, split_markdown(path.read_text(), path.name))


async def main() -> None:
    await open_pool()
    try:
        print(f"Stored {await ingest()} policy chunks")
    finally:
        await close_pool()


if __name__ == "__main__":
    asyncio.run(main())
