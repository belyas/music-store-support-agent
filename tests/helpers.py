"""Build the FastAPI app with test doubles and talk to it in the test's event loop."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import fakeredis
import httpx
from langgraph.checkpoint.memory import InMemorySaver

from music_support.agent.builder import build_support_agent
from music_support.agent.classifier import build_classifier
from music_support.api.app import create_app
from tests.fakes import scripted, tool_call

TRIAGE = {"category": "billing", "urgency": "high", "sentiment": "angry", "summary": "Charged twice."}


def fake_classifier(triage: dict | None = TRIAGE):
    """Classifier on a scripted model; ``None`` makes every classification fail."""
    triages = [tool_call("TicketClassification", triage) if triage else "not a tool call"] * 20
    return build_classifier(scripted(*triages))


def make_app(
    *replies, triage: dict | None = TRIAGE, use_database: bool = False, use_mcp: bool = False, **factories
):
    factories.setdefault(
        "agent_factory",
        lambda extra_tools: build_support_agent(
            scripted(*replies),
            checkpointer=InMemorySaver(),
            classifier=fake_classifier(triage),
            extra_tools=extra_tools,
        ),
    )
    factories.setdefault("redis_factory", lambda: fakeredis.aioredis.FakeRedis(decode_responses=True))
    return create_app(use_database=use_database, use_mcp=use_mcp, **factories)


@asynccontextmanager
async def running(app) -> AsyncIterator[httpx.AsyncClient]:
    # httpx + ASGITransport runs the app inside the test's own event loop. That
    # matters because the async Postgres pool is bound to the loop that opened it;
    # Starlette's TestClient would run the app in a separate loop and break it.
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
