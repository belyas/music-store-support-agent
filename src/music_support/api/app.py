"""FastAPI application: chat API, sign-in and the static customer page.

Run with::

    uv run uvicorn music_support.api.app:app --reload
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import BaseModel, Field
from redis.asyncio import Redis

from music_support import auth
from music_support.agent.builder import build_support_agent
from music_support.agent.classifier import TicketClassification
from music_support.agent.context_window import is_summary
from music_support.api.attachments import ImageAttachment, has_image, user_message
from music_support.api.deps import (
    SESSION_COOKIE,
    SessionDep,
    enforce_rate_limit,
    set_session_cookie,
    thread_key,
)
from music_support.api.staff import router as staff_router
from music_support.api.turns import (
    ThreadStatus,
    close_unanswered_actions,
    config_for,
    ensure_approval,
    run_turn,
    thread_status,
)
from music_support.config import get_settings
from music_support.db import pool
from music_support.db.schema import ensure_app_schema
from music_support.mcp_tickets.client import open_ticket_tools
from music_support.redis_ops import sessions
from music_support.redis_ops.client import set_redis
from music_support.redis_ops.thread_lock import ThreadBusy, is_busy, thread_lock

logger = logging.getLogger(__name__)
# Uvicorn only sets up its own loggers. Show this app's info lines, and the Groq
# client's "Retrying request ... in N seconds" lines when it hits a rate limit.
logging.basicConfig(format="%(levelname)s:     %(name)s: %(message)s")
for name in ("music_support", "groq"):
    logging.getLogger(name).setLevel(logging.INFO)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
LOGIN_ATTEMPTS_PER_MINUTE = 10


# ---------------------------------------------------------------- request/response models


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    image: ImageAttachment | None = Field(default=None, description="Receipt or screenshot")
    thread_id: str | None = Field(default=None, max_length=64, description="Omit to start a new chat")


class ChatResponse(BaseModel):
    reply: str
    thread_id: str
    ticket: TicketClassification | None = None
    escalated: bool = False
    pending_approval: bool = False


class HistoryMessage(BaseModel):
    role: str
    text: str
    image: bool = False  # the message had an image attached (not sent back: it can be large)


class History(BaseModel):
    messages: list[HistoryMessage]
    # pending_approval: waiting for a rep. processing: a run is still writing the
    # reply. idle: the history is complete.
    status: ThreadStatus


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=120)
    account_number: int = Field(gt=0)


class Me(BaseModel):
    name: str
    role: str


# ---------------------------------------------------------------- app factory


def default_agent(extra_tools: list) -> Any:
    # The checkpointer shares the app's connection pool (opened in the lifespan).
    return build_support_agent(checkpointer=AsyncPostgresSaver(pool.get_pool()), extra_tools=extra_tools)


def default_redis() -> Redis:
    return Redis.from_url(get_settings().redis_url, decode_responses=True)


def create_app(
    agent_factory: Callable[[list], Any] = default_agent,
    redis_factory: Callable[[], Redis] = default_redis,
    use_database: bool = True,
    use_mcp: bool = True,
) -> FastAPI:
    """Build the app. Tests pass their own factories (scripted model, fake Redis)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Every resource is registered on one exit stack right after it opens, so a
        # failure at any later startup step (or during shutdown) still closes what
        # was already opened, in reverse order.
        async with AsyncExitStack() as stack:
            # Only close the pool if this app opened it (tests share one pool across apps).
            if use_database and not pool.is_open():
                await pool.open_pool()
                stack.push_async_callback(pool.close_pool)
            if use_database:
                # Creates the checkpoint and app tables on first run; a no-op afterwards.
                await AsyncPostgresSaver(pool.get_pool()).setup()
                await ensure_app_schema()
            app.state.redis = redis_factory()
            stack.push_async_callback(app.state.redis.aclose)
            set_redis(app.state.redis)  # lets tools and the LLM cache reach Redis
            stack.callback(set_redis, None)
            # The MCP server session stays open until the stack closes at shutdown.
            extra_tools = await open_ticket_tools(stack) if use_mcp else []
            # Build the agent once at startup, not per request: compiling the graph is not free.
            app.state.agent = agent_factory(extra_tools)
            yield

    app = FastAPI(title="Chinook Music Support", lifespan=lifespan)

    # ------------------------------------------------------------ auth

    @app.post("/api/auth/login", response_model=Me)
    async def login(body: LoginRequest, request: Request, response: Response) -> Me:
        if not get_settings().demo_login:
            raise HTTPException(
                status_code=403, detail="Sign-in is turned off. Set DEMO_LOGIN=true to try the demo."
            )
        client = request.client.host if request.client else "unknown"
        # Throttle by IP: account numbers are short, so unthrottled guessing would be easy.
        await enforce_rate_limit(request, f"login:{client}", LOGIN_ATTEMPTS_PER_MINUTE)
        context = await auth.authenticate(body.email, body.account_number)
        if context is None:
            raise HTTPException(status_code=401, detail="Email or account number is incorrect.")

        redis = request.app.state.redis
        # Always issue a new token on login (and drop the old one) so a session id
        # handed out before sign-in can't be reused afterwards (session fixation).
        await sessions.delete_session(redis, request.cookies.get(SESSION_COOKIE))
        set_session_cookie(request, response, await sessions.create_session(redis, context))
        return Me(name=context.name, role=context.role)

    @app.post("/api/auth/logout", status_code=204)
    async def logout(request: Request, response: Response) -> None:
        await sessions.delete_session(request.app.state.redis, request.cookies.get(SESSION_COOKIE))
        response.delete_cookie(SESSION_COOKIE)

    @app.get("/api/auth/me", response_model=Me)
    async def me(session: SessionDep) -> Me:
        return Me(name=session.context.name, role=session.context.role)

    # ------------------------------------------------------------ chat

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, request: Request, session: SessionDep) -> ChatResponse:
        await enforce_rate_limit(request, f"chat:{session.owner}", get_settings().rate_limit_per_minute)
        thread_id = body.thread_id or uuid.uuid4().hex
        key = thread_key(session, thread_id)
        agent, redis = request.app.state.agent, request.app.state.redis
        try:
            # The lock is held from the check below until the reply is saved, so no
            # other message or rep decision can run on this thread in between.
            async with thread_lock(redis, key):
                state = await agent.aget_state(config_for(key))
                # A thread paused for approval must not take new input: a new message
                # would start a fresh run and leave the paused tool call unanswered.
                if state.interrupts:
                    raise HTTPException(
                        status_code=409, detail="Please wait: a support rep is reviewing your request."
                    )
                # Only new messages are sent: the checkpointer reloads the earlier turns.
                closed = close_unanswered_actions(state.values.get("messages", []))
                new = [*closed, user_message(body.message, body.image)]
                turn = await run_turn(agent, redis, {"messages": new}, key, session.context)
        except ThreadBusy:
            raise HTTPException(status_code=409, detail="Still working on your previous message.") from None
        return ChatResponse(
            reply=turn.reply,
            thread_id=thread_id,
            ticket=turn.triage,
            escalated=turn.escalated,
            pending_approval=turn.pending_approval,
        )

    @app.get("/api/chat/{thread_id}/history", response_model=History)
    async def history(thread_id: str, request: Request, session: SessionDep) -> History:
        key = thread_key(session, thread_id)
        redis = request.app.state.redis
        busy = await is_busy(redis, key)  # before the snapshot, see thread_status
        state = await request.app.state.agent.aget_state(config_for(key))
        if state.interrupts:
            # ponytail: one INSERT ... ON CONFLICT DO NOTHING per poll while paused;
            # move it to a startup sweep if that ever shows up in the database load.
            await ensure_approval(redis, key, state.interrupts, session.context, state.values.get("triage"))
        # Show only what a person would see: skip tool calls and raw tool output.
        messages = []
        for m in state.values.get("messages", []):
            if is_summary(m):
                messages.append(HistoryMessage(role="summary", text="Earlier messages were summarized."))
            elif isinstance(m, HumanMessage):
                messages.append(HistoryMessage(role="user", text=m.text, image=has_image(m)))
            elif isinstance(m, AIMessage) and m.text and not m.tool_calls:
                messages.append(HistoryMessage(role="assistant", text=m.text))
        return History(
            messages=messages,
            status=thread_status(state, busy),
        )

    app.include_router(staff_router)

    # ------------------------------------------------------------ pages

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/staff", include_in_schema=False)
    async def staff_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "staff.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
