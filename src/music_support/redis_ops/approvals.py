"""Live notifications about approvals, over Redis pub/sub.

The approvals themselves live in Postgres (db/approvals.py). This channel only
tells open staff pages that something changed, so they update without polling.
"""

from __future__ import annotations

import json
import logging

from redis.asyncio import Redis
from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

CHANNEL = "approvals"


async def publish(redis: Redis, event: str, approval: dict) -> None:
    """Best effort: if Redis is down the approval is still saved, and staff pages
    reload the full list from Postgres whenever their stream reconnects."""
    try:
        await redis.publish(CHANNEL, json.dumps({"event": event, "approval": approval}))
    except RedisError:
        logger.exception("Could not publish approval event %s", event)
