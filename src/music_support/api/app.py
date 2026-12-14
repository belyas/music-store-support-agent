"""FastAPI application: chat API, sign-in and the static customer page.

Run with::

    uv run uvicorn music_support.api.app:app --reload
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain.messages import AIMessage, HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from pydantic import BaseModel, Field
from redis.asyncio import Redis

from music_support import auth
from music_support.agent.builder import build_support_agent
from music_support.agent.classifier import TicketClassification
from music_support.agent.context import SupportContext
from music_support.config import get_settings
from music_support.db import pool
from music_support.db.schema import ensure_app_schema
from music_support.mcp_tickets.client import open_ticket_tools
from music_support.redis_ops import rate_limit, sessions
from music_support.redis_ops.client import set_redis

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
SESSION_COOKIE = "session"
LOGIN_ATTEMPTS_PER_MINUTE = 10


# ---------------------------------------------------------------- request/response models


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, max_length=64, description="Omit to start a new chat")


class ChatResponse(BaseModel):
    reply: str
    thread_id: str
    ticket: TicketClassification | None = None
    escalated: bool = False


class HistoryMessage(BaseModel):
    role: str
    text: str


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=120)
    account_number: int = Field(gt=0)


class Me(BaseModel):
    name: str
    role: str


# ---------------------------------------------------------------- sessions


@dataclass(frozen=True)
class Session:
    token: str
    context: SupportContext

    @property
    def owner(self) -> str:
        """Stable id of whoever owns this session's chat threads."""
        if self.context.user_id is not None:
            return f"{self.context.role}:{self.context.user_id}"
        # Guests are identified by their session. Hash the token so the secret
        # itself never ends up in thread ids stored in Postgres.
        return "guest:" + hashlib.sha256(self.token.encode()).hexdigest()[:16]


def _set_cookie(request: Request, response: Response, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=sessions.SESSION_TTL_SECONDS,
        httponly=True,  # page JavaScript cannot read it, so XSS cannot steal it
        samesite="lax",  # not sent on cross-site POSTs, which blocks CSRF on the API
        secure=request.url.scheme == "https",
    )


async def current_session(request: Request, response: Response) -> Session:
    """The caller's session; a fresh guest session if they have none (or it expired)."""
    redis = request.app.state.redis
    token = request.cookies.get(SESSION_COOKIE)
    context = await sessions.get_session(redis, token)
    if context is None:
        context = SupportContext()
        token = await sessions.create_session(redis, context)
        _set_cookie(request, response, token)
    return Session(token=token, context=context)


SessionDep = Annotated[Session, Depends(current_session)]


def thread_config(session: Session, thread_id: str) -> dict:
    # The checkpoint key combines the session owner with the client's thread id,
    # so one user can never load or continue another user's conversation, even
    # with a guessed or stolen thread id.
    return {"configurable": {"thread_id": f"{session.owner}:{thread_id}"}}


async def enforce_rate_limit(request: Request, key: str, limit: int) -> None:
    try:
        await rate_limit.hit(request.app.state.redis, key, limit)
    except rate_limit.RateLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a moment.",
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc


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
        # Only close the pool if this app opened it (tests share one pool across apps).
        owns_pool = use_database and not pool.is_open()
        if use_database:
            await pool.open_pool()
            # Creates the checkpoint and app tables on first run; a no-op afterwards.
            await AsyncPostgresSaver(pool.get_pool()).setup()
            await ensure_app_schema()
        # The exit stack keeps the MCP server session open until shutdown.
        async with AsyncExitStack() as stack:
            extra_tools = await open_ticket_tools(stack) if use_mcp else []
            # Build the agent once at startup, not per request: compiling the graph is not free.
            app.state.agent = agent_factory(extra_tools)
            app.state.redis = redis_factory()
            set_redis(app.state.redis)  # lets tools and the LLM cache reach Redis
            yield
            set_redis(None)
            await app.state.redis.aclose()
        if owns_pool:
            await pool.close_pool()

    app = FastAPI(title="Chinook Music Support", lifespan=lifespan)

    # ------------------------------------------------------------ auth

    @app.post("/api/auth/login", response_model=Me)
    async def login(body: LoginRequest, request: Request, response: Response) -> Me:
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
        _set_cookie(request, response, await sessions.create_session(redis, context))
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
        # Only the new message is sent: the checkpointer reloads the earlier turns of
        # this thread. Triage now happens inside the agent and lands in its state.
        result = await request.app.state.agent.ainvoke(
            {"messages": [HumanMessage(body.message)]},
            thread_config(session, thread_id),
            context=session.context,
        )
        return ChatResponse(
            reply=result["messages"][-1].text,
            thread_id=thread_id,
            ticket=result.get("triage"),
            escalated="escalation" in result,
        )

    @app.get("/api/chat/{thread_id}/history", response_model=list[HistoryMessage])
    async def history(thread_id: str, request: Request, session: SessionDep) -> list[HistoryMessage]:
        state = await request.app.state.agent.aget_state(thread_config(session, thread_id))
        # Show only what a person would see: skip tool calls and raw tool output.
        return [
            HistoryMessage(role="user" if isinstance(m, HumanMessage) else "assistant", text=m.text)
            for m in state.values.get("messages", [])
            if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and m.text and not m.tool_calls)
        ]

    # ------------------------------------------------------------ pages

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
