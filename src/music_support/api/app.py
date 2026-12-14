"""FastAPI application: the chat API plus the static customer page.

Run with::

    uv run uvicorn music_support.api.app:app --reload
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain.messages import HumanMessage
from pydantic import BaseModel, Field

from music_support.agent.builder import build_support_agent

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    reply: str


def create_app(agent_factory: Callable[[], Any] = build_support_agent) -> FastAPI:
    """Build the app. Tests pass their own ``agent_factory`` with a scripted model."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Build the agent once at startup, not per request: compiling the graph is not free.
        app.state.agent = agent_factory()
        yield

    app = FastAPI(title="Chinook Music Support", lifespan=lifespan)

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        result = await request.app.state.agent.ainvoke({"messages": [HumanMessage(body.message)]})
        return ChatResponse(reply=result["messages"][-1].text)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
