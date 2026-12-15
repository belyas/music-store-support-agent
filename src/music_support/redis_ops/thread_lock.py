"""One agent run per chat thread at a time.

Two runs on the same thread would start from the same checkpoint and write
competing branches (for example two browser tabs, or a customer message racing a
rep's decision). Both the chat and the staff resume take this lock first.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from redis.asyncio import Redis
from redis.asyncio.lock import Lock
from redis.exceptions import LockError, RedisError

logger = logging.getLogger(__name__)

# The lock's lease. It is renewed every third of it while the run goes on, so it
# only runs out if the process holding it dies (and then it frees the thread).
LOCK_SECONDS = 60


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
    renewer = asyncio.create_task(_keep_alive(lock))
    try:
        yield
    finally:
        renewer.cancel()
        # gather(return_exceptions=True) waits for the renewer without re-raising
        # whatever stopped it, so the release below always runs.
        await asyncio.gather(renewer, return_exceptions=True)
        # If the lease was lost there is nothing of ours to free.
        with suppress(RedisError):
            await lock.release()


async def _keep_alive(lock: Lock) -> None:
    while True:
        await asyncio.sleep(LOCK_SECONDS / 3)
        try:
            # Resets the lease to LOCK_SECONDS, only if the lock is still ours.
            await lock.reacquire()
        except LockError:
            # ponytail: only logged. The lock only goes if Redis lost the key (a
            # restart or eviction); the run carries on and could overlap another.
            logger.warning("Lost the thread lock %s while a run was still going", lock.name)
            return
        except RedisError:
            # A network blip: keep the run going and try again on the next round.
            logger.warning("Could not renew the thread lock %s", lock.name, exc_info=True)


async def is_busy(redis: Redis, thread_key: str) -> bool:
    return bool(await redis.exists(_name(thread_key)))
