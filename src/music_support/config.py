"""Application settings, read once from the environment (and a local ``.env``)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    database_url: str
    redis_url: str
    model: str
    strong_model: str
    rate_limit_per_minute: int
    embedding_model: str
    demo_login: bool


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv()
    return Settings(
        database_url=os.getenv("DATABASE_URL", "postgresql://localhost/music_support"),
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        # Any "provider:model" string init_chat_model understands.
        model=os.getenv("LC_MODEL", "google_genai:gemini-3.5-flash-lite"),
        # Used instead of `model` for angry, urgent or long conversations.
        strong_model=os.getenv("LC_STRONG_MODEL", "google_genai:gemini-3.5-flash"),
        rate_limit_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "20")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
        # Sign-in with email + record id is only safe on sample data, so it is off
        # unless explicitly turned on for a demo.
        demo_login=os.getenv("DEMO_LOGIN", "false").strip().lower() in {"1", "true", "yes"},
    )
