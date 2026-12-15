"""Login sessions stored in Redis under an unguessable token, with a sliding expiry."""

from __future__ import annotations

import json
import secrets
from dataclasses import asdict

from redis.asyncio import Redis

from music_support.agent.context import SupportContext

SESSION_TTL_SECONDS = 30 * 60


def _key(token: str) -> str:
    return f"session:{token}"


async def create_session(redis: Redis, context: SupportContext) -> str:
    # 32 random bytes: infeasible to guess, and nothing about the user is encoded in it.
    token = secrets.token_urlsafe(32)
    await redis.set(_key(token), json.dumps(asdict(context)), ex=SESSION_TTL_SECONDS)
    return token


async def get_session(redis: Redis, token: str | None) -> SupportContext | None:
    if not token:
        return None
    # GETEX reads the session and pushes its expiry back in one atomic step, so an
    # active user stays signed in while an idle session still times out.
    raw = await redis.getex(_key(token), ex=SESSION_TTL_SECONDS)
    return SupportContext(**json.loads(raw)) if raw else None


async def peek_session(redis: Redis, token: str | None) -> SupportContext | None:
    """Read a session without extending it (for background checks that aren't user activity)."""
    raw = await redis.get(_key(token)) if token else None
    return SupportContext(**json.loads(raw)) if raw else None


async def delete_session(redis: Redis, token: str | None) -> None:
    if token:
        await redis.delete(_key(token))
