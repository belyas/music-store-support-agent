"""Run one agent turn and handle human-approval interrupts.

Shared by the customer chat (a new message) and the staff page (a resume with
the rep's decision), since both can end in the same three ways: a reply, an
escalation, or a new pause for approval.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from redis.asyncio import Redis

from music_support.agent.context import SupportContext
from music_support.redis_ops import approvals

WAITING_FOR_APPROVAL = (
    "I've prepared that for you. A member of our support team needs to approve it; "
    "you'll see the result here as soon as they do."
)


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
    result = await agent.ainvoke(agent_input, config_for(thread_key), context=context)
    common = {"triage": result.get("triage"), "escalated": "escalation" in result}

    # HumanInTheLoopMiddleware stopped the graph before a sensitive tool. The run
    # is checkpointed mid-step; it only continues when someone resumes this
    # thread with a decision for each pending action.
    if interrupts := result.get("__interrupt__"):
        actions = [action for i in interrupts for action in i.value["action_requests"]]
        await approvals.create(
            redis,
            approvals.Approval(
                thread_key=thread_key, context=asdict(context), actions=actions, triage=result.get("triage")
            ),
        )
        return TurnResult(reply=WAITING_FOR_APPROVAL, pending_approval=True, **common)

    return TurnResult(reply=result["messages"][-1].text, pending_approval=False, **common)


async def is_waiting_for_approval(agent: Any, thread_key: str) -> bool:
    state = await agent.aget_state(config_for(thread_key))
    return bool(state.interrupts)
