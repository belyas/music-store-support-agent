"""Staff API: review the agent's paused actions and stream new ones live."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel

from music_support.api.deps import RepDep
from music_support.api.turns import run_turn
from music_support.redis_ops import approvals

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
async def list_approvals(request: Request, rep: RepDep) -> list[dict]:
    return [asdict(a) for a in await approvals.list_pending(request.app.state.redis)]


@router.post("/approvals/{approval_id}", response_model=DecisionResult)
async def decide(approval_id: str, body: DecisionRequest, request: Request, rep: RepDep) -> DecisionResult:
    redis = request.app.state.redis
    approval = await approvals.get(redis, approval_id)
    if approval is None:
        raise HTTPException(status_code=404, detail="Approval not found.")
    if len(body.decisions) != len(approval.actions):
        raise HTTPException(status_code=422, detail=f"Expected {len(approval.actions)} decisions.")
    resume = [to_resume(d, a) for d, a in zip(body.decisions, approval.actions, strict=True)]

    if not await approvals.claim(redis, approval_id):
        raise HTTPException(status_code=409, detail="Another rep already handled this request.")
    try:
        # Resume the paused run: same thread, and the customer's own context, so
        # the refund tool acts on the customer's account, not the rep's.
        turn = await run_turn(
            request.app.state.agent,
            redis,
            Command(resume={"decisions": resume}),
            approval.thread_key,
            approval.support_context,
        )
    except Exception:
        await approvals.release(redis, approval_id)  # don't lose the request on a crash
        raise
    await approvals.publish(redis, "resolved", approval)
    return DecisionResult(reply=turn.reply, pending_approval=turn.pending_approval)


@router.get("/events")
async def events(request: Request, rep: RepDep) -> StreamingResponse:
    """Server-Sent Events: one message per new or resolved approval."""

    async def stream() -> AsyncIterator[str]:
        pubsub = request.app.state.redis.pubsub()
        await pubsub.subscribe(approvals.CHANNEL)
        try:
            yield "retry: 3000\n\n"  # tells the browser how soon to reconnect if dropped
            while not await request.is_disconnected():
                message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=KEEPALIVE_SECONDS)
                if message is None:
                    # A comment line every 15 s keeps proxies from closing an idle stream.
                    yield ": keepalive\n\n"
                    continue
                yield f"data: {message['data']}\n\n"
        except asyncio.CancelledError:  # client went away mid-wait
            pass
        finally:
            await pubsub.unsubscribe(approvals.CHANNEL)
            await pubsub.aclose()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
