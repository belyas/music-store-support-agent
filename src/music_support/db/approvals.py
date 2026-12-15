"""Pending staff approvals, stored in Postgres.

Postgres is the record of what is waiting for a rep; Redis only announces
changes (see redis_ops/approvals.py). Rows never expire: a paused chat stays
paused until a rep decides, so its approval must not disappear before that.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from psycopg.types.json import Jsonb

from music_support.agent.context import SupportContext
from music_support.db.pool import fetch_all

# A rep's claim lasts this long. If the server dies mid-decision the claim is
# never finished, and after the lease the approval shows up again for any rep.
LEASE = "10 minutes"

COLUMNS = "approval_id, thread_key, interrupts, context, triage, status, created_at::text AS created_at"


@dataclass
class Approval:
    thread_key: str  # full checkpoint thread id (owner + client thread id)
    interrupts: list[dict]  # [{"id": interrupt id, "actions": [{name, args, description}]}]
    context: dict
    triage: dict | None = None
    approval_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "pending"
    created_at: str | None = None

    @property
    def actions(self) -> list[dict]:
        return [action for interrupt in self.interrupts for action in interrupt["actions"]]

    @property
    def interrupt_ids(self) -> set[str]:
        return {interrupt["id"] for interrupt in self.interrupts}

    @property
    def support_context(self) -> SupportContext:
        return SupportContext(**self.context)

    def to_dict(self) -> dict[str, Any]:
        """What the staff page and the pub/sub events see."""
        return {
            "approval_id": self.approval_id,
            "thread_key": self.thread_key,
            "context": self.context,
            "actions": self.actions,
            "triage": self.triage,
            "created_at": self.created_at,
        }


def _row(row: dict) -> Approval:
    return Approval(**row)


async def create(approval: Approval) -> Approval:
    [row] = await fetch_all(
        f"""
        INSERT INTO approval (approval_id, thread_key, interrupts, context, triage)
        VALUES (%s, %s, %s, %s, %s)
        RETURNING {COLUMNS}
        """,
        (
            approval.approval_id,
            approval.thread_key,
            Jsonb(approval.interrupts),
            Jsonb(approval.context),
            Jsonb(approval.triage) if approval.triage is not None else None,
        ),
    )
    return _row(row)


async def get(approval_id: str) -> Approval | None:
    rows = await fetch_all(f"SELECT {COLUMNS} FROM approval WHERE approval_id = %s", (approval_id,))
    return _row(rows[0]) if rows else None


# Waiting for a rep: never claimed, or claimed by a rep whose lease ran out.
OPEN = f"(status = 'pending' OR (status = 'processing' AND claimed_at < now() - interval '{LEASE}'))"


async def list_pending() -> list[Approval]:
    rows = await fetch_all(f"SELECT {COLUMNS} FROM approval WHERE {OPEN} ORDER BY created_at")
    return [_row(r) for r in rows]


async def claim(approval_id: str) -> Approval | None:
    """Take an approval for one rep. The UPDATE ... WHERE is atomic, so when two
    reps decide at the same moment exactly one gets the row back."""
    rows = await fetch_all(
        f"""
        UPDATE approval SET status = 'processing', claimed_at = now()
        WHERE approval_id = %s AND {OPEN}
        RETURNING {COLUMNS}
        """,
        (approval_id,),
    )
    return _row(rows[0]) if rows else None


async def finish(approval_id: str, status: str = "resolved") -> None:
    await fetch_all(
        "UPDATE approval SET status = %s, resolved_at = now() WHERE approval_id = %s RETURNING 1",
        (status, approval_id),
    )


async def release(approval_id: str) -> None:
    """Hand a claimed approval back, e.g. when the chat was busy."""
    await fetch_all(
        "UPDATE approval SET status = 'pending', claimed_at = NULL "
        "WHERE approval_id = %s AND status = 'processing' RETURNING 1",
        (approval_id,),
    )
