"""Pending human approvals, kept in Redis and announced over pub/sub.

When the agent pauses before a refund or email, the API stores an approval
record here and publishes an event. The staff page listens to that channel
(through SSE) and shows the request immediately, without polling.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime

from redis.asyncio import Redis

from music_support.agent.context import SupportContext

CHANNEL = "approvals"
PENDING_SET = "approvals:pending"
RECORD_TTL_SECONDS = 7 * 24 * 3600


@dataclass
class Approval:
    thread_key: str  # full checkpoint thread id (owner + client thread id)
    context: dict  # the customer's SupportContext, needed to resume as them
    actions: list[dict]  # [{name, args, description}] awaiting a decision
    triage: dict | None = None
    approval_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    @property
    def support_context(self) -> SupportContext:
        return SupportContext(**self.context)


def _key(approval_id: str) -> str:
    return f"approval:{approval_id}"


async def publish(redis: Redis, event: str, approval: Approval) -> None:
    await redis.publish(CHANNEL, json.dumps({"event": event, "approval": asdict(approval)}))


async def create(redis: Redis, approval: Approval) -> Approval:
    async with redis.pipeline(transaction=True) as pipe:
        pipe.set(_key(approval.approval_id), json.dumps(asdict(approval)), ex=RECORD_TTL_SECONDS)
        pipe.sadd(PENDING_SET, approval.approval_id)
        await pipe.execute()
    await publish(redis, "created", approval)
    return approval


async def get(redis: Redis, approval_id: str) -> Approval | None:
    raw = await redis.get(_key(approval_id))
    return Approval(**json.loads(raw)) if raw else None


async def list_pending(redis: Redis) -> list[Approval]:
    ids = sorted(await redis.smembers(PENDING_SET))
    records = [await get(redis, i) for i in ids]
    return sorted((r for r in records if r), key=lambda a: a.created_at)


async def claim(redis: Redis, approval_id: str) -> bool:
    """Atomically take an approval off the pending set.

    SREM returns 1 for exactly one caller, so if two reps click "approve" at the
    same moment only one of them resumes the agent; the other gets False.
    """
    return await redis.srem(PENDING_SET, approval_id) == 1


async def release(redis: Redis, approval_id: str) -> None:
    """Put an approval back if resuming failed, so it isn't lost."""
    await redis.sadd(PENDING_SET, approval_id)
