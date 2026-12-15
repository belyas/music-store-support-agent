"""Run one agent turn and handle human-approval interrupts.

Shared by the customer chat (a new message) and the staff page (a resume with
the rep's decision), since both can end in the same three ways: a reply, an
escalation, or a new pause for approval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from redis.asyncio import Redis

from music_support.agent.context import SupportContext
from music_support.db import approvals
from music_support.redis_ops import approvals as notify

WAITING_FOR_APPROVAL = (
    "I've prepared that for you. A member of our support team needs to approve it; "
    "you'll see the result here as soon as they do."
)

ThreadStatus = Literal["idle", "processing", "pending_approval"]


@dataclass
class TurnResult:
    reply: str
    triage: dict | None
    escalated: bool
    pending_approval: bool


async def ensure_approval(
    redis: Redis, thread_key: str, interrupts: Any, context: SupportContext, triage: dict | None
) -> None:
    """Make sure the staff queue has an approval for these pending interrupts.

    The checkpoint (the pause) and the approval row are two separate writes. If the
    server dies between them, the chat would be paused with nothing in the queue.
    Besides run_turn, the chat history calls this for any pause it sees, which
    rebuilds a missing approval; for an existing one it changes nothing."""
    approval, created = await approvals.create(
        approvals.Approval(
            thread_key=thread_key,
            # Keep each interrupt's id: a decision must resume exactly the pause
            # it was made for, never a later one on the same thread.
            interrupts=[{"id": i.id, "actions": i.value["action_requests"]} for i in interrupts],
            context=asdict(context),
            triage=triage,
        )
    )
    if created:
        await notify.publish(redis, "created", approval.to_dict())


def config_for(thread_key: str) -> dict:
    return {"configurable": {"thread_id": thread_key}}


async def run_turn(
    agent: Any, redis: Redis, agent_input: Any, thread_key: str, context: SupportContext
) -> TurnResult:
    """Callers must hold the thread lock (redis_ops.thread_lock)."""
    result = await agent.ainvoke(agent_input, config_for(thread_key), context=context)
    common = {"triage": result.get("triage"), "escalated": "escalation" in result}

    # HumanInTheLoopMiddleware stopped the graph before a sensitive tool. The run
    # is checkpointed mid-step; it only continues when someone resumes this
    # thread with a decision for each pending action.
    if interrupts := result.get("__interrupt__"):
        await ensure_approval(redis, thread_key, interrupts, context, result.get("triage"))
        return TurnResult(reply=WAITING_FOR_APPROVAL, pending_approval=True, **common)

    return TurnResult(reply=result["messages"][-1].text, pending_approval=False, **common)


async def is_paused(agent: Any, thread_key: str) -> bool:
    """True while the graph has steps left: waiting for a rep, or a run that
    stopped part-way (e.g. a crash after a rep approved, before the tool ran).
    Only meaningful under the thread lock, when no run is in progress."""
    return bool((await agent.aget_state(config_for(thread_key))).next)


def thread_status(state: Any, busy: bool) -> ThreadStatus:
    """Status of one checkpoint snapshot. ``busy`` must be read *before* the snapshot:
    a run releases the lock only after its reply is saved, so "not busy, then read"
    guarantees the snapshot already holds that reply. Read in the other order, a run
    could finish in between and the page would stop polling one message short."""
    if state.interrupts:
        return "pending_approval"
    if busy:
        return "processing"
    # Steps left but nobody running them: a rep's decision was accepted but the run
    # stopped before it finished. It is back in the staff queue to be finished.
    return "pending_approval" if state.next else "idle"
