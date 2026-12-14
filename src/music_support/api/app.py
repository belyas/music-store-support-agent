"""FastAPI application: the chat API plus the static customer page.

Run with::

    uv run uvicorn music_support.api.app:app --reload
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain.messages import HumanMessage
from pydantic import BaseModel, Field
from redis.asyncio import Redis

from music_support.agent.builder import build_support_agent
from music_support.agent.classifier import TicketClassification, build_classifier
from music_support.config import get_settings
from music_support.db.pool import close_pool, open_pool
from music_support.redis_ops import rate_limit

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    reply: str
    ticket: TicketClassification | None = None


def default_redis() -> Redis:
    return Redis.from_url(get_settings().redis_url, decode_responses=True)


async def enforce_rate_limit(request: Request, key: str) -> None:
    try:
        await rate_limit.hit(request.app.state.redis, key, get_settings().rate_limit_per_minute)
    except rate_limit.RateLimitExceeded as exc:
        raise HTTPException(
            status_code=429,
            detail="You're sending messages too quickly. Please wait a moment.",
            headers={"Retry-After": str(exc.retry_after)},
        ) from exc


async def classify(classifier: Any, message: str) -> TicketClassification | None:
    # Triage is nice to have: a failure here must never break the customer's chat.
    try:
        return await classifier.ainvoke({"message": message})
    except Exception:
        logger.exception("Ticket classification failed")
        return None


def create_app(
    agent_factory: Callable[[], Any] = build_support_agent,
    redis_factory: Callable[[], Redis] = default_redis,
    classifier_factory: Callable[[], Any] = build_classifier,
    use_database: bool = True,
) -> FastAPI:
    """Build the app. Tests pass their own factories (scripted model, fake Redis)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if use_database:
            await open_pool()
        # Build the agent once at startup, not per request: compiling the graph is not free.
        app.state.agent = agent_factory()
        app.state.classifier = classifier_factory()
        app.state.redis = redis_factory()
        yield
        await app.state.redis.aclose()
        if use_database:
            await close_pool()

    app = FastAPI(title="Chinook Music Support", lifespan=lifespan)

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        await enforce_rate_limit(request, f"ip:{request.client.host if request.client else 'unknown'}")
        # Triage and answer at the same time: the classifier adds no extra wait.
        result, ticket = await asyncio.gather(
            request.app.state.agent.ainvoke({"messages": [HumanMessage(body.message)]}),
            classify(request.app.state.classifier, body.message),
        )
        return ChatResponse(reply=result["messages"][-1].text, ticket=ticket)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
