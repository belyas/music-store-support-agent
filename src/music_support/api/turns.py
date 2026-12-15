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
from music_support.redis_ops.thread_lock import is_busy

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
        approval = await approvals.create(
            approvals.Approval(
                thread_key=thread_key,
                # Keep each interrupt's id: a decision must resume exactly the pause
                # it was made for, never a later one on the same thread.
                interrupts=[{"id": i.id, "actions": i.value["action_requests"]} for i in interrupts],
                context=asdict(context),
                triage=result.get("triage"),
            )
        )
        await notify.publish(redis, "created", approval.to_dict())
        return TurnResult(reply=WAITING_FOR_APPROVAL, pending_approval=True, **common)

    return TurnResult(reply=result["messages"][-1].text, pending_approval=False, **common)


async def pending_interrupt_ids(agent: Any, thread_key: str) -> set[str]:
    state = await agent.aget_state(config_for(thread_key))
    return {i.id for i in state.interrupts}


async def thread_status(agent: Any, redis: Redis, thread_key: str) -> ThreadStatus:
    if await pending_interrupt_ids(agent, thread_key):
        return "pending_approval"
    # A run (a new message or a rep's resume) holds the lock until its reply is
    # saved, so "processing" covers the gap where the pause is gone but the
    # customer's answer isn't written yet.
    return "processing" if await is_busy(redis, thread_key) else "idle"
