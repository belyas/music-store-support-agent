# Music Store Support Agent

AI customer support agent for an online music store, built step by step with
LangChain, LangGraph, PostgreSQL + pgvector and Redis.

## Setup

```bash
uv sync
cp .env.example .env
uv run python -m music_support.db.seed   # load the Chinook store data into Postgres
uv run python -m music_support.rag.ingest  # embed the policy handbook into pgvector
```
