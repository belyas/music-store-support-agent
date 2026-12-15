"""One agent run per chat thread at a time.

Two runs on the same thread would start from the same checkpoint and write
competing branches (for example two browser tabs, or a customer message racing a
rep's decision). Both the chat and the staff resume take this lock first.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from redis.asyncio import Redis
from redis.exceptions import LockError

# ponytail: a fixed lease, not renewed while the run is going. A turn longer than
# this loses the lock; extend it with lock.extend() in a background task if model
# runs ever get that slow.
LOCK_SECONDS = 300


class ThreadBusy(Exception):
    """Another run holds this thread right now."""


def _name(thread_key: str) -> str:
    return f"lock:thread:{thread_key}"


@asynccontextmanager
async def thread_lock(redis: Redis, thread_key: str) -> AsyncIterator[None]:
    # redis-py's Lock stores a random token, and release only deletes the key if
    # the token is still ours, so an expired run can't free someone else's lock.
    lock = redis.lock(_name(thread_key), timeout=LOCK_SECONDS, blocking=False)
    if not await lock.acquire():
        raise ThreadBusy
    try:
        yield
    finally:
        # If the lease ran out mid-run there is nothing of ours left to free.
        with suppress(LockError):
            await lock.release()


async def is_busy(redis: Redis, thread_key: str) -> bool:
    return bool(await redis.exists(_name(thread_key)))
