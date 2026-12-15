"""Staff API: review the agent's paused actions and stream new ones live."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel
from redis.exceptions import RedisError

from music_support.api.deps import RepDep
from music_support.api.turns import config_for, run_turn
from music_support.db import approvals
from music_support.redis_ops import approvals as notify
from music_support.redis_ops import sessions
from music_support.redis_ops.thread_lock import ThreadBusy, thread_lock

router = APIRouter(prefix="/api/staff", tags=["staff"])

KEEPALIVE_SECONDS = 15


class Decision(BaseModel):
    type: Literal["approve", "reject", "edit"]
    message: str | None = None  # reject: explanation the agent passes on
    args: dict | None = None  # edit: the corrected tool arguments


class DecisionRequest(BaseModel):
    decisions: list[Decision]


class DecisionResult(BaseModel):
    reply: str
    pending_approval: bool


def to_resume(decision: Decision, action: dict) -> dict:
    """Translate the staff page's decision into HumanInTheLoopMiddleware's format."""
    if decision.type == "approve":
        return {"type": "approve"}
    if decision.type == "reject":
        return {"type": "reject", "message": decision.message or "Rejected by support staff."}
    if decision.args is None:
        raise HTTPException(status_code=422, detail="An edit needs the corrected arguments.")
    # The tool name always comes from the original request: a rep can change the
    # arguments of a refund, but cannot turn it into a different action.
    return {"type": "edit", "edited_action": {"name": action["name"], "args": decision.args}}


@router.get("/approvals")
async def list_approvals(rep: RepDep) -> list[dict]:
    return [a.to_dict() for a in await approvals.list_pending()]


def resume_command(approval: approvals.Approval, decisions: list[dict]) -> Command:
    """Map the decisions onto the interrupts they answer, by interrupt id.

    A bare Command(resume=...) applies to whatever pause the thread has *now*;
    keying it by id means a decision can only ever settle the pause it was made for.
    """
    resume, start = {}, 0
    for interrupt in approval.interrupts:
        count = len(interrupt["actions"])
        resume[interrupt["id"]] = {"decisions": decisions[start : start + count]}
        start += count
    return Command(resume=resume)


@router.post("/approvals/{approval_id}", response_model=DecisionResult)
async def decide(approval_id: str, body: DecisionRequest, request: Request, rep: RepDep) -> DecisionResult:
    redis, agent = request.app.state.redis, request.app.state.agent
    approval = await approvals.get(approval_id)
    if approval is None:
        raise HTTPException(status_code=404, detail="Approval not found.")
    if len(body.decisions) != len(approval.actions):
        raise HTTPException(status_code=422, detail=f"Expected {len(approval.actions)} decisions.")
    decisions = [to_resume(d, a) for d, a in zip(body.decisions, approval.actions, strict=True)]

    claimed = await approvals.claim(approval_id, decisions)
    if claimed is None:
        raise HTTPException(status_code=409, detail="Another rep already handled this request.")
    key = approval.thread_key
    try:
        async with thread_lock(redis, key):
            state = await agent.aget_state(config_for(key))
            if approval.interrupt_ids <= {i.id for i in state.interrupts}:
                # The normal case: answer exactly the pause this approval was made for.
                agent_input: Any = resume_command(approval, claimed.decisions)
            elif approval.decisions is not None and state.next and not state.interrupts:
                # A decision was already accepted and the run stopped before the action
                # finished. Run the remaining steps; the stored decision stands.
                agent_input = None
            else:
                # The pause this approval was made for is gone (already decided). Never
                # apply the decision to whatever the thread is waiting on now.
                await approvals.finish(approval_id, "stale")
                await notify.publish(redis, "resolved", approval.to_dict())
                raise HTTPException(status_code=409, detail="This request is out of date.")
            # Resume as the customer, so the refund tool acts on their account, not the rep's.
            turn = await run_turn(agent, redis, agent_input, key, approval.support_context)
    except ThreadBusy:
        await approvals.release(approval_id)
        raise HTTPException(status_code=409, detail="That chat is busy, try again in a moment.") from None
    except HTTPException:
        raise
    except BaseException:
        # Also on cancellation (client gone, server shutting down).
        await asyncio.shield(_recover(agent, approval))
        raise
    await approvals.finish(approval_id)
    await notify.publish(redis, "resolved", approval.to_dict())
    return DecisionResult(reply=turn.reply, pending_approval=turn.pending_approval)


async def _recover(agent: Any, approval: approvals.Approval) -> None:
    """Settle an approval whose run failed part-way. A missing pause doesn't mean
    the action ran: LangGraph consumes the interrupt *before* the tool executes."""
    state = await agent.aget_state(config_for(approval.thread_key))
    if approval.interrupt_ids <= {i.id for i in state.interrupts}:
        await approvals.release(approval.approval_id)  # the decision never got in
    elif state.next:
        # The decision got in but the run didn't finish: reopen it with the decision
        # kept, so the next submit finishes the run instead of deciding again.
        await approvals.release(approval.approval_id, keep_decision=True)
    else:
        await approvals.finish(approval.approval_id)


@router.get("/events")
async def events(request: Request, rep: RepDep) -> StreamingResponse:
    """Server-Sent Events: one message per new or resolved approval."""

    redis = request.app.state.redis

    async def still_a_rep() -> bool:
        # The stream outlives the request that opened it, so check the session again
        # on every loop: signing out (or the session expiring) must stop the feed.
        # peek, not get: an open tab alone shouldn't keep the session alive forever.
        context = await sessions.peek_session(redis, rep.token)
        return context is not None and context.role == "rep"

    async def stream() -> AsyncIterator[str]:
        pubsub = redis.pubsub()
        try:
            await pubsub.subscribe(notify.CHANNEL)
            yield "retry: 3000\n\n"  # tells the browser how soon to reconnect if dropped
            while not await request.is_disconnected():
                message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=KEEPALIVE_SECONDS)
                # Checked after the wait, right before anything is sent: the session can
                # end while we wait, and an approval holds another customer's details.
                if not await still_a_rep():
                    # A named event, so the page stops reconnecting instead of retrying.
                    yield "event: signed-out\ndata: {}\n\n"
                    return
                if message is None:
                    # A comment line every 15 s keeps proxies from closing an idle stream.
                    yield ": keepalive\n\n"
                    continue
                yield f"data: {message['data']}\n\n"
        except asyncio.CancelledError:  # client went away mid-wait
            pass
        finally:
            # aclose() must run even if unsubscribing fails (e.g. Redis went away),
            # or the pub/sub connection leaks.
            try:
                with suppress(RedisError):
                    await pubsub.unsubscribe(notify.CHANNEL)
            finally:
                await pubsub.aclose()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
